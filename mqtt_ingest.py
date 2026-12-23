import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any

import paho.mqtt.client as mqtt
from schema_registry import validate_payload

DB_PATH = Path(__file__).parent / "aquapulse_live.db"
MQTT_BROKER = "broker.hivemq.com"
MQTT_PORT = 1883
MQTT_TOPIC = "aquapulse/+/telemetry"


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS telemetry_live (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            received_at TEXT NOT NULL,
            pond_id TEXT NOT NULL,
            timestamp TEXT,
            temperature_c REAL,
            turbidity_ntu REAL,
            do_raw REAL,
            ph REAL,
            ammonia_raw REAL,
            nitrate_raw REAL,
            status TEXT NOT NULL,
            issues_json TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS quarantine_live (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            received_at TEXT NOT NULL,
            pond_id TEXT NOT NULL,
            raw_payload TEXT NOT NULL,
            issues_json TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


def persist_payload(conn: sqlite3.Connection, pond_id: str, payload: Dict[str, Any]) -> str:
    now_iso = datetime.now(timezone.utc).isoformat()
    record, issues = validate_payload(payload)
    status = "QUARANTINED" if issues else "HEALTHY"

    conn.execute(
        """
        INSERT INTO telemetry_live (
            received_at, pond_id, timestamp, temperature_c, turbidity_ntu,
            do_raw, ph, ammonia_raw, nitrate_raw, status, issues_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_iso,
            pond_id,
            str(record.get("timestamp", now_iso)),
            record.get("Temperature_C"),
            record.get("Turbidity_NTU"),
            record.get("DO_raw"),
            record.get("pH"),
            record.get("Ammonia_raw"),
            record.get("Nitrate_raw"),
            status,
            json.dumps(issues),
        ),
    )

    if issues:
        conn.execute(
            """
            INSERT INTO quarantine_live (received_at, pond_id, raw_payload, issues_json)
            VALUES (?, ?, ?, ?)
            """,
            (now_iso, pond_id, json.dumps(payload), json.dumps(issues)),
        )

    conn.commit()
    return status


def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"[MQTT] Connected to {MQTT_BROKER} (rc={reason_code}). Subscribing to '{MQTT_TOPIC}'...")
    client.subscribe(MQTT_TOPIC)


def on_message(client, userdata, msg):
    pond_id = msg.topic.split("/")[1] if "/" in msg.topic else "unknown"
    try:
        payload = json.loads(msg.payload.decode("utf-8"))
        status = persist_payload(userdata["conn"], pond_id, payload)
        print(f"[{pond_id}] {status} | payload={payload}")
    except Exception as exc:
        print(f"[{pond_id}] ERROR parsing payload: {exc}")


if __name__ == "__main__":
    conn = init_db()
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, userdata={"conn": conn})
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
    print("AquaPulse v2 MQTT Ingestion Worker running. Press Ctrl+C to stop.")
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print("\nShutting down MQTT worker cleanly.")
        conn.close()
