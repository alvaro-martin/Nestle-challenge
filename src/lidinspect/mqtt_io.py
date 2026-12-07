"""MQTT transport and the shared ingest path.

Event flow: simulator -> publisher -> broker -> subscriber -> ingest_event() -> SQLite.
DirectPublisher skips the broker and calls ingest_event() in-process (tests / dev).
Broker host/port come from env MQTT_HOST / MQTT_PORT (default localhost:1883).
"""
import json
import os
from pathlib import Path

import paho.mqtt.client as mqtt

from . import storage
from .quality import Result

TOPIC = "nestle/line/{machine}/inspection"
TOPIC_FILTER = "nestle/line/+/inspection"
REQUIRED = ("lid_uid", "ts", "machine_id", "lot_id", "shift", "coil_batch", "sensors", "inspection")


def broker_from_env():
    return os.environ.get("MQTT_HOST", "localhost"), int(os.environ.get("MQTT_PORT", "1883"))


def validate_event(event: dict):
    missing = [k for k in REQUIRED if k not in event]
    if missing:
        raise ValueError(f"event missing fields: {missing}")


def ingest_event(db, spec, event: dict):
    """Validate an inspection event and store it (circularity computed by storage.record)."""
    validate_event(event)
    meta = {k: event[k] for k in ("lot_id", "machine_id", "shift", "coil_batch")}
    return storage.record(db, Result.from_dict(event["inspection"]), spec,
                          image=event.get("image"), meta=meta, ts=event["ts"],
                          sensors=event["sensors"], lid_uid=event["lid_uid"])


class DirectPublisher:
    """No-broker mode: same storage path as the subscriber, called in-process."""

    def __init__(self, db, spec):
        self.db, self.spec = db, spec

    def publish(self, event):
        ingest_event(self.db, self.spec, event)

    def close(self):
        pass


class MqttPublisher:
    def __init__(self, host=None, port=None):
        h, p = broker_from_env()
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="lid-simulator")
        self.client.connect(host or h, port or p)
        self.client.loop_start()

    def publish(self, event):
        info = self.client.publish(TOPIC.format(machine=event["machine_id"]),
                                   json.dumps(event), qos=1)
        info.wait_for_publish()

    def close(self):
        self.client.loop_stop()
        self.client.disconnect()


def handle_message(db, spec, payload: bytes) -> bool:
    """Process one MQTT payload. Returns False (and logs) if it is invalid."""
    try:
        ingest_event(db, spec, json.loads(payload))
        return True
    except (ValueError, KeyError, TypeError) as e:  # bad JSON or schema: skip, keep running
        print(f"[subscriber] skipped invalid message: {e}")
        return False


def run_subscriber(db, spec, host=None, port=None, on_stored=None):
    """Subscribe and store events. on_stored(count) is called after each stored event (optional hook)."""
    h, p = broker_from_env()
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="lid-subscriber")
    count = {"n": 0}
    # Readiness marker for container health checks: exists only while subscribed to the topic, so a
    # publisher can wait for it (otherwise events sent before the subscription is active are lost).
    ready = os.environ.get("SUBSCRIBER_READY_FILE")

    def on_subscribe(c, userdata, mid, reason_codes, properties):
        if ready:
            Path(ready).touch()

    def on_disconnect(c, userdata, flags, reason_code, properties):
        if ready:
            Path(ready).unlink(missing_ok=True)

    def on_connect(c, userdata, flags, reason_code, properties):
        c.subscribe(TOPIC_FILTER, qos=1)
        print(f"[subscriber] connected, listening on {TOPIC_FILTER}")

    def on_message(c, userdata, msg):
        if handle_message(db, spec, msg.payload):
            count["n"] += 1
            if count["n"] % 50 == 0:
                print(f"[subscriber] stored {count['n']} inspections")
            if on_stored:
                on_stored(count["n"])

    client.on_connect, client.on_message = on_connect, on_message
    client.on_subscribe, client.on_disconnect = on_subscribe, on_disconnect
    client.connect(host or h, port or p)
    client.loop_forever()
