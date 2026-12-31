"""One board, several ids: the bench lease asked under all of them.

A device id comes from the STM console when one is paired and from the ESP port
otherwise, so it moves with what else is plugged in. A claim therefore records
every id of the board (``Device.lease_ids``), and every other lease operation
passes the same ids, so that ``Bench`` compares like with like.
"""
from __future__ import annotations

from collections.abc import Sequence

from crosspad_hil.bench import Bench
from crosspad_hil.devices import BoardIds, Device


def ids_for(devices: Sequence[Device], device_id: str) -> BoardIds:
    """``device_id`` first, then the other ids of the one board it names.

    An id that names no attached board, or several, stands for itself only.
    """
    for d in devices:
        if d.id == device_id:
            return d.lease_ids()
    named = [d.lease_ids() for d in devices if device_id in d.lease_ids().own]
    if len(named) != 1:
        return BoardIds([device_id])
    return BoardIds([device_id, *(i for i in named[0] if i != device_id)], own=named[0].own)


def check(bench: Bench, ids: Sequence[str], holder: str | None, op: str, *,
          force: bool = False) -> dict:
    return bench.check(ids, holder, op, force=force)


def claim(bench: Bench, ids: Sequence[str], holder: str, purpose: str = "",
          ttl_s: float | None = None, *, force: bool = False) -> dict:
    return bench.claim(ids, holder, purpose, ttl_s, force=force)


def renew(bench: Bench, ids: Sequence[str], holder: str, ttl_s: float | None = None) -> dict:
    return bench.renew(ids, holder, ttl_s)


def release(bench: Bench, ids: Sequence[str], holder: str, firmware_left: str | None = None,
            *, force: bool = False) -> dict:
    return bench.release(ids, holder, firmware_left, force=force)


def touch(bench: Bench, ids: Sequence[str], holder: str | None) -> None:
    bench.touch(ids, holder)
