"""
In-memory, per-process cache of per-document retrieval indexes.

Nothing is persisted: an index is rebuilt from the canonical page text and
the stored chunk spans whenever needed. Keys include the upload's stored
filename (a uuid) and every version key, so a stale or foreign entry can
never be served; deleting a document evicts its entries.
"""

import threading
from collections import OrderedDict

MAX_ENTRIES = 8
_entries: "OrderedDict[tuple, object]" = OrderedDict()
_lock = threading.Lock()


def get(key: tuple):
    with _lock:
        value = _entries.get(key)
        if value is not None:
            _entries.move_to_end(key)
        return value


def put(key: tuple, value) -> None:
    with _lock:
        _entries[key] = value
        _entries.move_to_end(key)
        while len(_entries) > MAX_ENTRIES:
            _entries.popitem(last=False)


def evict(document_id: int) -> None:
    with _lock:
        for key in [key for key in _entries if key[0] == document_id]:
            del _entries[key]


def clear() -> None:
    with _lock:
        _entries.clear()
