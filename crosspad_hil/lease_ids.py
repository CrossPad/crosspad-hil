"""One board, several ids: the bench lease asked under all of them.

A device id comes from the STM console when one is paired and from the ESP port
otherwise, so it moves with what else is plugged in (``Device.lease_ids``). The
lease table is keyed by one id. Every lease operation goes through here, so a
lease taken under any of a board's ids is seen, renewed and given back.
"""
from __future__ import annotations

from collections.abc import Sequence

from crosspad_hil.bench import Bench
from crosspad_hil.devices import Device


def ids_for(devices: Sequence[Device], device_id: str) -> list[str]:
    """``device_id`` first, then every other id of any board that answers to it."""
    others: set[str] = set()
    for d in devices:
        if device_id in d.lease_ids():
            others.update(d.lease_ids())
    return [device_id, *sorted(others - {device_id})]


def _entries(bench: Bench, ids: Sequence[str]) -> dict[str, dict]:
    return {e["device"]: e for e in bench.status(history=0)["devices"] if e["device"] in ids}


def _leased_by(entries: dict[str, dict], ids: Sequence[str], holder: str) -> list[str]:
    return [i for i in ids
            if ((entries.get(i) or {}).get("lease") or {}).get("holder") == holder]


def check(bench: Bench, ids: Sequence[str], holder: str | None, op: str, *,
          force: bool = False) -> dict:
    """``Bench.check`` under every id: one refusal refuses. Renews the holder's own."""
    results = [bench.check(i, holder, op, force=force) for i in ids]
    return results[0]


def claim(bench: Bench, ids: Sequence[str], holder: str, purpose: str = "",
          ttl_s: float | None = None, *, force: bool = False) -> dict:
    mine = _leased_by(_entries(bench, ids), ids, holder)
    key = ids[0] if ids[0] in mine or not mine else mine[0]
    for other in ids:
        if other != key:
            bench.check(other, holder, "bench.claim", force=force)
    return bench.claim(key, holder, purpose, ttl_s, force=force)


def renew(bench: Bench, ids: Sequence[str], holder: str, ttl_s: float | None = None) -> dict:
    mine = _leased_by(_entries(bench, ids), ids, holder) or [ids[0]]
    results = [bench.renew(i, holder, ttl_s) for i in mine]
    return results[0]


def release(bench: Bench, ids: Sequence[str], holder: str, firmware_left: str | None = None,
            *, force: bool = False) -> dict:
    """The lease on the id asked for; only when that one is not the holder's, its others.

    ``force`` takes away one lease, never several: the ids of two boards nobody
    can tell apart overlap.
    """
    entries = _entries(bench, ids)
    if force:
        keys = [i for i in ids if (entries.get(i) or {}).get("lease")][:1]
    else:
        keys = [i for i in ids
                if i in _leased_by(entries, ids, holder)
                or any(q["holder"] == holder for q in (entries.get(i) or {}).get("queue", []))]
        if ids[0] in keys:
            keys = [ids[0]]
    results = [bench.release(i, holder, firmware_left, force=force) for i in keys or ids[:1]]
    return results[0]


def touch(bench: Bench, ids: Sequence[str], holder: str | None) -> None:
    for i in ids:
        bench.touch(i, holder)
