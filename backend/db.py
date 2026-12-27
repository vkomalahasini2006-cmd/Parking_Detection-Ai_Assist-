"""MongoDB access. Without MONGODB_URI an in-memory database is used (lost on restart)."""
import logging
import os
import threading
import time

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("parkvision.db")

_raw_uri = os.getenv("MONGODB_URI", "").strip().strip('"').strip("'")
PERSISTENT = bool(_raw_uri)
DB_CONNECTED = not PERSISTENT  # mongomock is always ready in-memory
DB_ERROR: str | None = None
_indexes_ready = False
_retry_in_progress = False
_last_attempt = 0.0
_RETRY_COOLDOWN = float(os.getenv("MONGODB_RETRY_SECONDS", "30"))
_init_lock = threading.Lock()

if PERSISTENT:
    from pymongo import MongoClient

    _client_kwargs: dict = {
        "tz_aware": True,
        "serverSelectionTimeoutMS": int(os.getenv("MONGODB_TIMEOUT_MS", "5000")),
        "connectTimeoutMS": 10000,
    }
    try:
        import certifi

        _client_kwargs["tlsCAFile"] = certifi.where()
    except ImportError:
        pass

    client = MongoClient(_raw_uri, **_client_kwargs)
else:
    import mongomock

    client = mongomock.MongoClient(tz_aware=True)

db = client[os.getenv("MONGODB_DB", "parkvision").strip() or "parkvision"]


def init_db() -> bool:
    """Verify MongoDB connectivity and ensure indexes without crashing startup on failure."""
    global DB_CONNECTED, DB_ERROR, _indexes_ready, _last_attempt
    if _indexes_ready:
        return DB_CONNECTED
    with _init_lock:
        if _indexes_ready:
            return DB_CONNECTED
        _last_attempt = time.monotonic()
        try:
            if PERSISTENT:
                client.admin.command("ping")
            db.users.create_index("email", unique=True)
            db.password_resets.create_index("token_hash", unique=True)
            db.password_resets.create_index("expires_at", expireAfterSeconds=0)
            db.events.create_index("ts")
            db.samples.create_index("ts")
            db.detections.create_index("ts")
            db.qr.create_index("code", unique=True)
            DB_CONNECTED = True
            DB_ERROR = None
            _indexes_ready = True
            if PERSISTENT:
                logger.info("MongoDB connected and indexes initialized.")
        except Exception as exc:
            DB_CONNECTED = False
            DB_ERROR = f"{type(exc).__name__}: {exc}"
            logger.warning("MongoDB initialization failed (%s). App running in degraded mode.", DB_ERROR)
        return DB_CONNECTED


def _retry_worker() -> None:
    global _retry_in_progress
    try:
        init_db()
    finally:
        _retry_in_progress = False


def schedule_reconnect() -> None:
    """Trigger a rate-limited background reconnect + index init without blocking callers."""
    global _retry_in_progress, _last_attempt
    if not PERSISTENT or _indexes_ready or _retry_in_progress:
        return
    if time.monotonic() - _last_attempt < _RETRY_COOLDOWN:
        return
    if not _init_lock.acquire(blocking=False):
        return
    try:
        if _indexes_ready or _retry_in_progress or (time.monotonic() - _last_attempt < _RETRY_COOLDOWN):
            return
        _retry_in_progress = True
        _last_attempt = time.monotonic()
        logger.info("Scheduling background MongoDB reconnect attempt.")
        threading.Thread(target=_retry_worker, daemon=True).start()
    finally:
        _init_lock.release()


def db_status() -> dict:
    """Return current database mode and connectivity state."""
    if PERSISTENT and not _indexes_ready:
        schedule_reconnect()
    return {"persistent": PERSISTENT, "connected": DB_CONNECTED, "error": DB_ERROR}


if not PERSISTENT:
    init_db()


def clean(doc):
    """Mongo document -> JSON-safe dict with a string id."""
    if doc is None:
        return None
    out = {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in doc.items() if k != "password"}
    if "_id" in out:
        out["id"] = str(out.pop("_id"))
    return out
