class RecordStore:
    def __init__(self, store):
        self._store = store

    def write_record(self, key, field_a, field_b, field_c):
        """Write all three fields atomically using versioned staged keys.

        Fields are staged under a new version namespace and only become visible
        once the version pointer is committed. A crash mid-write leaves the
        previously committed record intact (or no record if none existed).
        """
        current = self._store.get(f"{key}:version")
        next_version = (current or 0) + 1
        prefix = f"{key}:v{next_version}"
        self._store.set(f"{prefix}:a", field_a)
        self._store.set(f"{prefix}:b", field_b)
        self._store.set(f"{prefix}:c", field_c)
        self._store.set(f"{key}:version", next_version)

    def _read_record(self, key):
        """Read a record, returning None if any field is missing. Test helper."""
        version = self._store.get(f"{key}:version")
        prefix = f"{key}:v{version}" if version is not None else key
        a = self._store.get(f"{prefix}:a")
        b = self._store.get(f"{prefix}:b")
        c = self._store.get(f"{prefix}:c")
        if a is None or b is None or c is None:
            return None
        return {"a": a, "b": b, "c": c}

    def _validate_record(self, key):
        """True if record exists and all fields are non-empty strings. Test helper."""
        rec = self._read_record(key)
        if rec is None:
            return False
        return all(isinstance(v, str) and v for v in rec.values())
