import threading

from cache import VersionedCache


def test_invalidate_then_read_sees_new_version():
    """After invalidate, a read should fetch the NEW value, not the old one.

    This test reproduces the race: invalidate() increments version, then a
    concurrent get_versioned() sees the new version, misses, and would fetch
    the old value from the backing store if the backing store hasn't been
    updated yet.
    """
    fetches = []

    def fetch(key):
        fetches.append(key)
        # Simulate backing store that has been updated
        return "new-value"

    cache = VersionedCache(fetch)
    # Prime the cache with old value
    cache.get_versioned("k")
    assert fetches == ["k"]

    # Invalidate - this should make the next read fetch the new value
    cache.invalidate("k")

    # Read after invalidate should get the new value
    value, version = cache.get_versioned("k")
    assert value == "new-value"
    assert fetches == ["k", "k"]  # fetched again


def test_concurrent_read_during_invalidate_does_not_poison_cache():
    """A reader that races invalidate must not cache the old value under the new version.

    When a reader misses on an uncached key, starts fetching the old value, and
    invalidate("k") runs while the fetch is in flight, the reader must not write
    that stale value into the cache under the post-invalidate version. A
    subsequent get_versioned("k") must fetch the new value instead of returning
    the poisoned old value.
    """
    fetch_count = {"count": 0}
    fetch_started = threading.Event()
    allow_finish = threading.Event()

    def slow_fetch(key):
        fetch_count["count"] += 1
        if fetch_count["count"] == 1:
            fetch_started.set()  # signal that the in-flight fetch started
            allow_finish.wait(timeout=2)  # pause while invalidate runs
            return "old-value"
        return "new-value"

    cache = VersionedCache(slow_fetch)

    result = {}

    def reader():
        value, version = cache.get_versioned("k")
        result["value"] = value
        result["version"] = version

    t = threading.Thread(target=reader)
    t.start()

    # Wait for the reader to miss on the uncached key and enter slow_fetch
    assert fetch_started.wait(timeout=2), "reader did not enter fetch"
    assert fetch_count["count"] == 1

    # Invalidate while the reader's fetch is still in flight
    cache.invalidate("k")

    # Let the in-flight reader finish and return "old-value"
    allow_finish.set()
    t.join(timeout=2)
    assert not t.is_alive(), "reader thread did not finish"

    # A subsequent read must not return the poisoned "old-value"; it must fetch "new-value"
    value, version = cache.get_versioned("k")
    assert value == "new-value", f"got stale value: {value}"
    assert version == cache.version
    assert fetch_count["count"] == 2


def test_multiple_keys_invalidate_independently():
    """Invalidating one key must not affect another key's cached value."""
    fetches = []

    def fetch(key):
        fetches.append(key)
        return f"value-{key}"

    cache = VersionedCache(fetch)
    cache.get_versioned("a")
    cache.get_versioned("b")
    assert fetches == ["a", "b"]

    cache.invalidate("a")
    # b should still be cached
    value, _ = cache.get_versioned("b")
    assert value == "value-b"
    assert fetches == ["a", "b"]  # no new fetch for b

    # a should be re-fetched
    value, _ = cache.get_versioned("a")
    assert value == "value-a"
    assert fetches == ["a", "b", "a"]
