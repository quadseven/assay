import threading


class CacheMiss(Exception):
    pass


class VersionedCache:
    def __init__(self, fetch):
        self._fetch = fetch
        self._data = {}
        self._key_versions = {}
        self._version = 0
        self._lock = threading.Lock()

    @property
    def version(self):
        return self._version

    def get_versioned(self, key):
        """Return (value, version) for key, fetching if needed."""
        with self._lock:
            key_ver = self._key_versions.get(key, 0)
            entry = self._data.get(key)
            if entry is not None and entry[1] == key_ver:
                return entry[0], entry[2]
        # Miss or stale: fetch outside the lock and only cache if key was not invalidated
        value = self._fetch(key)
        with self._lock:
            current_key_ver = self._key_versions.get(key, 0)
            current_ver = self._version
            if current_key_ver == key_ver:
                self._data[key] = (value, key_ver, current_ver)
            return value, current_ver

    def invalidate(self, key):
        """Mark key as stale so next get_versioned re-fetches."""
        with self._lock:
            self._version += 1
            self._key_versions[key] = self._version
            self._data.pop(key, None)
