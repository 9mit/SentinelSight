"""SentinelSight Backend - Configuration."""

import os
from pathlib import Path

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///sentinelsight.db")

SNAPSHOTS_DIR = Path(os.getenv("SNAPSHOT_DIR", "snapshots"))

DEFAULT_PROCESSING_FPS = int(os.getenv("PROCESSING_FPS", "5"))
RECONNECT_DELAY_SECONDS = int(os.getenv("RECONNECT_DELAY", "5"))
MAX_RECONNECT_ATTEMPTS = int(os.getenv("MAX_RECONNECT_ATTEMPTS", "10"))

YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
DEVICE = os.getenv("DEVICE", "cpu")

DETECT_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

LOITERING_TIME_THRESHOLD = int(os.getenv("LOITERING_THRESHOLD", "10"))

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
