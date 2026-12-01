"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank.
"""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    # Full parcel_id avoids depot skew (e.g. "HCM" accounts for 45% of parcels).
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # Deterministic across spawned processes (unlike Python's randomised SipHash `hash()`).
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % n
