# mqtt_publisher.py  (Python 3.7 friendly)
import json
import time
import random
import argparse
import signal
import sys

import paho.mqtt.client as mqtt

def on_connect(client, userdata, flags, rc):
    print("[connect] rc={}".format(rc))

def on_disconnect(client, userdata, rc):
    if rc != 0:
        print("[disconnect] Unexpected disconnect")
    else:
        print("[disconnect] Expected disconnect")

def on_publish(client, userdata, mid):
    print("[publish] mid={}".format(mid))

def main():
    parser = argparse.ArgumentParser(description="ECE180D MQTT Publisher")
    parser.add_argument("--broker", default="test.mosquitto.org", help="MQTT broker host")
    parser.add_argument("--port", type=int, default=1883, help="MQTT broker port")
    parser.add_argument("--topic-base", default="ece180d", help="Base topic (will publish to subpaths)")
    parser.add_argument("--count", type=int, default=10, help="Number of messages to send")
    parser.add_argument("--qos", type=int, default=1, choices=[0, 1, 2], help="QoS level")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between publishes")
    args = parser.parse_args()

    # MQTT v3.1.1 for broad compatibility
    client = mqtt.Client(protocol=mqtt.MQTTv311)
    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_publish = on_publish

    # Last Will so others can see if we drop
    client.will_set("{}/status".format(args.topic_base),
                    payload='{"publisher":"offline"}',
                    qos=1,
                    retain=False)

    # ---- Blocking connect to avoid "client not connected" errors ----
    client.connect(args.broker, port=args.port, keepalive=60)
    client.loop_start()

    def _stop(*_):
        print("\n[shutdown] stopping publisher...")
        try:
            client.publish("{}/status".format(args.topic_base),
                           payload='{"publisher":"stopping"}',
                           qos=args.qos,
                           retain=False)
            time.sleep(0.1)
        finally:
            client.loop_stop()
            client.disconnect()
        sys.exit(0)

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    # Announce we're online
    client.publish("{}/status".format(args.topic_base),
                   payload='{"publisher":"online"}',
                   qos=args.qos,
                   retain=False)

    # Rotate payload types: int, float, text, JSON, bytes
    def make_payload(i):
        kind = i % 5
        if kind == 0:
            return ("{}/numbers/int".format(args.topic_base), i)
        elif kind == 1:
            return ("{}/numbers/float".format(args.topic_base), random.random() * 100.0)
        elif kind == 2:
            return ("{}/text".format(args.topic_base), "hello from publisher #{}".format(i))
        elif kind == 3:
            data = {"user": "drew", "ok": True, "idx": i, "vals": [i, i+1, i+2]}
            return ("{}/json".format(args.topic_base), json.dumps(data))
        else:
            raw = bytes([i % 256, (i+1) % 256, (i+2) % 256])
            return ("{}/bytes".format(args.topic_base), raw)

    print("[start] publishing {} messages to broker '{}' (QoS={})"
          .format(args.count, args.broker, args.qos))

    for i in range(args.count):
        topic, payload = make_payload(i)
        info = client.publish(topic, payload=payload, qos=args.qos)
        info.wait_for_publish()  # safe now because we're connected
        print("[sent] topic='{}' payload={!r}".format(topic, payload))
        time.sleep(args.interval)

    _stop()

if __name__ == "__main__":
    main()
