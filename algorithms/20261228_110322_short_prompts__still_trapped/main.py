from __future__ import annotations
from typing import Optional
from engine import PrefixCache

def test_add_and_get() -> None:
    cache = PrefixCache(capacity=3)
    cache.add("hello", "world")
    cache.add("foo", "bar")
    assert cache.get("hello") == "world", "Failed to retrieve cached value"
    assert cache.get("foo") == "bar", "Failed to retrieve cached value"
    assert cache.get("unknown") is None, "Non-existent key should return None"

def test_eviction() -> None:
    cache = PrefixCache(capacity=2)
    cache.add("a", "1")
    cache.add("b", "2")
    cache.add("c", "3")  # Should evict 'a'
    assert "a" not in cache, "Eviction failed: 'a' should have been evicted"
    assert cache.get("b") == "2", "Existing entry lost after eviction"
    assert cache.get("c") == "3", "New entry not found after eviction"

def test_lru_update() -> None:
    cache = PrefixCache(capacity=2)
    cache.add("x", "10")
    cache.add("y", "20")
    # Access 'x' to make it most recently used
    _ = cache.get("x")
    cache.add("z", "30")  # Should evict 'y'
    assert "y" not in cache, "LRU update failed: 'y' should have been evicted"
    assert "x" in cache, "LRU update failed: 'x' should remain"

def test_metastable_behavior() -> None:
    cache = PrefixCache(capacity=2)
    cache.add("meta", "data")
    assert cache.get("meta") == "data", "Initial retrieval failed"
    cache.set_metastable(True)
    assert cache.is_metastable(), "Metastable flag not set"
    assert cache.get("meta") is None, "Metastable cache should return None"
    cache.set_metastable(False)
    assert cache.get("meta") == "data", "Cache should recover after metastable cleared"

def test_edge_cases() -> None:
    cache = PrefixCache(capacity=1)
    # Empty prefix
    cache.add("", "empty")
    assert cache.get("") == "empty", "Empty prefix handling failed"
    # Very long prefix
    long_prefix = "p" * 1000
    cache.add(long_prefix, "long")
    assert cache.get(long_prefix) == "long", "Long prefix handling failed"

def run_all_tests() -> None:
    test_add_and_get()
    test_eviction()
    test_lru_update()
    test_metastable_behavior()
    test_edge_cases()
    print("All tests passed successfully.")

if __name__ == "__main__":
    run_all_tests()
    # Demo
    demo_cache = PrefixCache(capacity=3)
    demo_cache.add("quick", "brown")
    demo_cache.add("lazy", "dog")
    print(f"Cache contains 'quick': {demo_cache.get('quick')}")
    print(f"Cache contains 'lazy': {demo_cache.get('lazy')}")
    demo_cache.set_metastable(True)
    print(f"After metastable, 'quick': {demo_cache.get('quick')}")
    demo_cache.set_metastable(False)
    print(f"After recovery, 'quick': {demo_cache.get('quick')}")
