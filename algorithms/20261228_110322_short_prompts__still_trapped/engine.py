from __future__ import annotations
from typing import Optional
from custom_types import CacheState, PrefixEntry

class PrefixCache:
    """
    A simple LRU prefix cache that can enter a metastable state.
    When metastable, cache lookups return None to simulate failure.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("Capacity must be a positive integer")
        self._state = CacheState(capacity=capacity)

    def add(self, prefix: str, output: str) -> None:
        """
        Add a prefix-output pair to the cache.
        If the prefix already exists, update its output and move it to the front.
        Evicts the least recently used entry if capacity is exceeded.
        """
        if not isinstance(prefix, str) or not isinstance(output, str):
            raise TypeError("Prefix and output must be strings")

        entry = PrefixEntry(prefix=prefix, output=output)
        if prefix in self._state.entries:
            # Update existing entry
            self._state.entries[prefix] = entry
            self._state.order.remove(prefix)
            self._state.order.insert(0, prefix)
        else:
            # Insert new entry
            if len(self._state.entries) >= self._state.capacity:
                # Evict LRU
                lru_prefix = self._state.order.pop()
                del self._state.entries[lru_prefix]
            self._state.entries[prefix] = entry
            self._state.order.insert(0, prefix)

    def get(self, prefix: str) -> Optional[str]:
        """
        Retrieve the cached output for a given prefix.
        Returns None if the prefix is not cached or if the cache is metastable.
        """
        if self._state.metastable:
            return None
        entry = self._state.entries.get(prefix)
        if entry is None:
            return None
        # Update LRU order
        self._state.order.remove(prefix)
        self._state.order.insert(0, prefix)
        return entry.output

    def set_metastable(self, state: bool) -> None:
        """
        Set the metastable flag of the cache.
        """
        if not isinstance(state, bool):
            raise TypeError("Metastable state must be a boolean")
        self._state.metastable = state

    def is_metastable(self) -> bool:
        """
        Return True if the cache is in a metastable state.
        """
        return self._state.metastable

    def __len__(self) -> int:
        """
        Return the number of cached entries.
        """
        return len(self._state.entries)

    def __contains__(self, prefix: str) -> bool:
        """
        Check if a prefix is present in the cache.
        """
        return prefix in self._state.entries
