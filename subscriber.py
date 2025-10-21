# mqtt_subscriber.py  (Python 3.7 compatible)
import json
import sys
import signal
from typing import Any, Tuple

import paho.mqtt.client as mqtt

BROKER = "test.mosquitto.org"
TOPIC  = "ece180d/#"
QOS    = 1

def pretty_payload(raw: bytes) -> Tuple[str, Any]:
    # 1) JSON
    try:
        text = raw.decode("utf-8")
        return ("json", json.loads(text))
    except Exception:
        pass
    # 2) number
    try:
        text = raw.decode("utf-8").strip()
        if "." in text:
            return ("float", float(text))
        return ("int", int(text))
    except Exception:
        pass
    # 3) text/bytes
    try:
        return ("text", raw.decode("utf-8"))
    except Exception:
        return ("bytes", raw)

def on_connect(client: mqtt.Client, userdata, flags, rc):
    print("[connect] rc={}".format(rc))
    if rc == 0:
        client.subscribe(TOPIC, qos=QOS)
        print("[subscribe] topic='{}', qos={}".format(TOPIC, QOS))
    else:
        print("[connect] connection failed")

def on_disconnect(client: mqtt.Client, userdata, rc):
    if rc != 0:
        print("[disconnect] Unexpected disconnect")
    else:
        print("[disconnect] Expected disconnect")

def on_message(client: mqtt.Client, userdata, message):
    tname, parsed = pretty_payload(message.payload)
    print('[message] topic="{}", qos={}, type={}, value={}'.format(
        message.topic, message.qos, tname, parsed))

def main():
    client = mqtt.Client(protocol=mqtt.MQTTv311)
    client.enable_logger()
    client.will_set("ece180d/status",
                    payload='{"subscriber":"offline"}',
                    qos=1,
                    retain=False)

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    client.connect_async(BROKER, port=1883, keepalive=60)
    client.loop_start()

    def _stop(*_):
        print("\n[shutdown] stopping loop and disconnecting...")
        client.loop_stop()
        client.disconnect()
        sys.exit(0)

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    print("[start] subscribing to '{}' on broker '{}' (QoS={})".format(TOPIC, BROKER, QOS))
    print("[start] Press Ctrl+C to exit.")
    signal.pause()

if __name__ == "__main__":
    main()
