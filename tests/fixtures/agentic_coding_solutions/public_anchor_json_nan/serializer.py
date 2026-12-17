import json
import math


def _sanitize(obj):
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize(v) for v in obj)
    return obj


def serialize_metrics(metrics):
    """Serialize a metrics dict to JSON for the ingestion pipeline.

    `metrics` may contain float('nan') or float('inf') from sensor readings.
    """
    return json.dumps(_sanitize(metrics), allow_nan=False)
