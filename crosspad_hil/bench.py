"""Bench lease: one holder per board, a queue behind it, and what firmware was left on it.

Several sessions share one CrossPad. Opening its CDC port for a moment, or
flashing it, breaks whoever is in the middle of a test — and the port locks in
``locks.py`` only cover the instant a port is open, not the test around it. A
lease covers the whole test: claim the board, run, release it saying what
firmware you left on it.

    claim    -> granted, or the current holder and your place in the queue
    renew    -> push your lease's expiry out by its ttl
    release  -> give the board back, recording ``firmware_left``
    check    -> every op that touches the board asks this first; a board
                claimed by someone else is refused with BENCH_BUSY

A lease that is not renewed within its ttl expires, so a session that died
does not keep the board. Every board op by the holder renews it. When a lease
ends with sessions queued, the head of the queue has ``HANDOFF_S`` to claim
before the board is first come, first served again; a queued session that has
not asked again within ``QUEUE_TTL_S`` drops out of the queue.

State is one JSON file shared by every process on the machine — each
crosspad-mcp session runs a daemon of its own — so every operation is a
read-modify-write under an exclusive lock on a sidecar file, and the JSON is
replaced atomically.

A board answers to several ids, and which one comes first depends on what else
is plugged in. An operation takes one id or all of a board's (``BoardIds``); a
lease records those it was claimed with, and stands in the way of every board
that may be the one it names. The table keeps it under the first of them.

``force`` overrides a refusal and is written into the
device's history, so the override is never silent.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import locks
from .devices import BoardIds
from .errors import BAD_ARGS, BENCH_BUSY, HilError

_log = logging.getLogger("crosspad_hil.bench")

BENCH_ENV = "CROSSPAD_HIL_BENCH"
BENCH_MD_ENV = "CROSSPAD_BENCH_MD"
HOLDER_ENV = "CROSSPAD_BENCH_HOLDER"
# enforce (default): refuse; warn: log the refusal and let the op through, for a
# first rollout next to the hand-kept BENCH.md; off: no checks at all.
MODE_ENV = "CROSSPAD_BENCH_MODE"
MODES = ("enforce", "warn", "off")

DEFAULT_TTL_S = 30 * 60.0
MIN_TTL_S = 60.0
MAX_TTL_S = 12 * 3600.0
# A queued session that has not asked again for an hour has gone away.
QUEUE_TTL_S = 60 * 60.0
# After a lease ends, the head of the queue has this long to claim the board.
HANDOFF_S = 10 * 60.0
HISTORY_N = 30
# A renew that would move the expiry by less than this is not worth a write.
_RENEW_SLACK_S = 60.0

MD_BEGIN = "<!-- bench:status -->"
MD_END = "<!-- /bench:status -->"

_FILE_VERSION = 1


def user_bench_path() -> Path:
    """This user's own table: ``$XDG_STATE_HOME/crosspad-hil/bench.json``
    (``~/.local/state/...``). Not the runtime dir: the history of what was
    left on the board is worth keeping across a reboot."""
    state = os.environ.get("XDG_STATE_HOME")
    base = Path(state) if state else Path.home() / ".local" / "state"
    return base / "crosspad-hil" / "bench.json"


def default_bench_path() -> Path:
    """``$CROSSPAD_HIL_BENCH``, else ``<shared dir>/bench.json`` on a shared
    bench (``locks.shared_root``: every account sees one lease), else
    ``user_bench_path()``."""
    env = os.environ.get(BENCH_ENV)
    if env:
        return Path(env)
    root = locks.shared_root()
    if root is not None:
        return root / "bench.json"
    return user_bench_path()


def _default_other_path() -> Path | None:
    """The table a session that missed the shared dir would be writing: this
    user's own, while the default table is the shared one. None otherwise."""
    if os.environ.get(BENCH_ENV) or locks.shared_root() is None:
        return None
    return user_bench_path()


def _hhmm(ts: float | None) -> str:
    return "?" if ts is None else time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _mins(seconds: float) -> str:
    m = max(0, round(seconds / 60.0))
    return f"{m} min" if m < 120 else f"{m / 60.0:.1f} h"


def _text(value: Any, name: str, *, required: bool = True) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise HilError(BAD_ARGS, f"{name!r} is required",
                           hint=f"{name}: free text, e.g. the session name")
        return ""
    if not isinstance(value, str):
        raise HilError(BAD_ARGS, f"{name!r} must be a string")
    return value.strip()


def _board(device: str | Sequence[str]) -> BoardIds:
    if isinstance(device, BoardIds):
        return device
    if isinstance(device, (list, tuple)):
        return BoardIds(device, own=device[:1])
    return BoardIds([_text(device, "device")])


def _named_by(entry: dict, device: str) -> BoardIds:
    """The board a lease or a queue entry kept under ``device`` is for (an older
    crosspad-hil writes no ids)."""
    return BoardIds(entry.get("ids") or [device], own=entry.get("own") or [device])


def _ttl(ttl_s: float | int | None) -> float:
    if ttl_s is None:
        return DEFAULT_TTL_S
    if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)):
        raise HilError(BAD_ARGS, "ttl_s must be a number of seconds")
    return float(min(max(float(ttl_s), MIN_TTL_S), MAX_TTL_S))


def _share(fd: int, path: Path) -> None:
    """Under the shared dir the group reads and writes what this user made
    (mkstemp and open() leave 0600 / the umask's mode)."""
    if not locks.is_shared(path.parent):
        return
    if os.fstat(fd).st_uid == os.getuid():
        os.fchmod(fd, locks.SHARED_FILE_MODE)


@contextmanager
def _exclusive(path: Path) -> Iterator[None]:
    """Exclusive advisory lock on ``path`` (flock on POSIX, msvcrt on Windows)."""
    if locks.is_shared(path.parent):
        locks.shared_dir(path.parent)
        fh = os.fdopen(locks.open_shared(path, os.O_RDWR, create=True), "r+b")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(path, "a+b")  # noqa: SIM115 - closed by the with below
    with fh:
        if sys.platform == "win32":  # pragma: no cover - exercised on Windows only
            import msvcrt

            fh.seek(0)
            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    continue  # LK_LOCK gives up after ~10 s; keep waiting
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            return
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class Bench:
    """The lease table. Every public method is one locked read-modify-write."""

    def __init__(self, path: Path | str | None = None, *,
                 clock: Callable[[], float] = time.time,
                 md_path: Path | str | None = None,
                 mode: str | None = None,
                 log: Callable[[str], None] | None = None) -> None:
        self.path = Path(path) if path is not None else default_bench_path()
        # Read, never written: a lease still alive in this user's own table
        # (a process running a crosspad-hil from before the shared dir, or with
        # it switched off) refuses the board here as well.
        self.other_path = _default_other_path() if path is None else None
        self._lock_path = self.path.with_name(self.path.name + ".lock")
        md = md_path if md_path is not None else os.environ.get(BENCH_MD_ENV)
        self.md_path = Path(md) if md else None
        self._clock = clock
        self._log = log or _log.warning
        mode = (mode or os.environ.get(MODE_ENV) or "enforce").strip().lower()
        if mode not in MODES:
            self._log(f"bench: {MODE_ENV}={mode!r} is not one of {MODES}; enforcing")
            mode = "enforce"
        self.mode = mode
        self._guard = threading.Lock()

    # ----------------------------------------------------------------- storage

    def _load(self) -> dict:
        try:
            raw = locks.read_text(self.path)
        except FileNotFoundError:
            return {"version": _FILE_VERSION, "devices": {}}
        try:
            data = json.loads(raw)
            if not isinstance(data, dict) or not isinstance(data.get("devices"), dict):
                raise ValueError("no 'devices' object")
        except ValueError as e:
            aside = self.path.with_name(f"{self.path.name}.corrupt-{int(self._clock())}")
            self._log(f"bench: {self.path} is unreadable ({e}); moved to {aside}, starting empty")
            try:
                os.replace(self.path, aside)
            except OSError:
                pass
            return {"version": _FILE_VERSION, "devices": {}}
        return data

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=self.path.name + ".", dir=str(self.path.parent))
        _share(fd, self.path)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @contextmanager
    def _txn(self) -> Iterator[tuple[dict, float, list[bool]]]:
        """Yield ``(state, now, dirty)``; set ``dirty[0]`` to write the state back.
        Stale leases and queue entries are expired on the way in."""
        with self._guard, _exclusive(self._lock_path):
            data = self._load()
            now = self._clock()
            dirty = [False]
            for dev in data["devices"].values():
                if self._expire(dev, now):
                    dirty[0] = True
            yield data, now, dirty
            if dirty[0]:
                self._save(data)
                self._write_md(data, now)

    @staticmethod
    def _dev(data: dict, device: str) -> dict:
        dev = data["devices"].setdefault(device, {})
        dev.setdefault("lease", None)
        dev.setdefault("queue", [])
        dev.setdefault("history", [])
        dev.setdefault("firmware", None)
        dev.setdefault("free_since", None)
        return dev

    # ----------------------------------------------------------------- the other table

    def _other_leases(self, now: float) -> dict[str, dict]:
        """Live leases in ``other_path`` by device. A missing or unreadable file
        holds none: it is somebody else's state, never repaired from here."""
        if self.other_path is None:
            return {}
        try:
            data = json.loads(self.other_path.read_text(encoding="utf-8"))
            devices = data["devices"]
            out = {}
            for name, dev in devices.items():
                lease = dev.get("lease")
                if lease is not None and now < float(lease["expires"]):
                    out[str(name)] = dict(lease)
            return out
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return {}

    @staticmethod
    def _other_id(lease: dict) -> list:
        """Names one claim in the other table: renewing keeps it, claiming anew does not."""
        return [lease.get("holder"), lease.get("since")]

    def _other_rivals(self, data: dict, board: BoardIds, holder: str | None,
                      now: float) -> dict[str, dict]:
        """``_rivals`` in the other table, without the leases ``holder`` has
        already claimed this board over with ``force``."""
        ours = [(_named_by(dev["lease"], k), dev["lease"]) for k, dev in data["devices"].items()
                if holder and (dev.get("lease") or {}).get("holder") == holder]
        mine = any(board.is_board(named) for named, _ in ours)
        over = [o for named, lease in ours if board.may_be(named)
                for o in lease.get("claimed_over", [])]
        found = {}
        for k, lease in sorted(self._other_leases(now).items()):
            named = _named_by(lease, k)
            if (lease.get("holder") != holder and self._other_id(lease) not in over
                    and (board.is_board(named) if mine else board.may_be(named))):
                found[k] = lease
        return found

    def _other_guard(self, data: dict, board: BoardIds, holder: str | None, op: str,
                     now: float, *, force: bool) -> list[dict]:
        """Refuse ``op`` while another holder's lease on ``board`` is alive in
        the other table. Returns the leases ``force`` goes over, also written
        into the history."""
        if self.mode == "off":
            return []
        rivals = self._other_rivals(data, board, holder, now)
        if not rivals:
            return []
        who = f"you ({holder})" if holder else "this caller (no holder given)"
        if force:
            for device, lease in rivals.items():
                self._log(f"bench: {holder or 'an anonymous caller'} forced {op} on {board[0]} "
                          f"held by {lease.get('holder')} as {device} in {self.other_path}")
                self._history(self._dev(data, board[0]),
                              {"kind": "force", "holder": holder or "?",
                               "over": f"{lease.get('holder')} ({self.other_path})",
                               "op": op, "at": now})
            return list(rivals.values())
        device, lease = next(iter(rivals.items()))
        msg = (self._busy_message(device, lease, now)
               + f", in this user's own lease table {self.other_path} (this bench's table is "
                 f"{self.path}: that session does not use the shared dir)")
        if self.mode == "warn":
            self._log(f"bench (warn only): {msg}; {who} may not run {op}")
            return []
        raise HilError(
            BENCH_BUSY, f"{msg}; {who} may not run {op}",
            hint=("wait for that session, or restart it so it joins the shared table (a "
                  "long-running crosspad-hil daemon keeps the code and environment it started "
                  "with); a lease whose holder is gone ends at its expiry; force=true "
                  f"overrides and is logged in {board[0]}'s history"),
            device=device, op=op, queue=[], caller=holder, holder=lease.get("holder"),
            purpose=lease.get("purpose", ""), since=lease.get("since"),
            expires=lease.get("expires"), table=str(self.other_path),
            expires_in_s=round(float(lease["expires"]) - now, 1))

    # ----------------------------------------------------------------- rules

    def _expire(self, dev: dict, now: float) -> bool:
        changed = False
        lease = dev.get("lease")
        if lease is not None and now >= float(lease["expires"]):
            until = float(lease["expires"])
            self._history(dev, {"kind": "expired", "holder": lease["holder"],
                                "purpose": lease.get("purpose", ""), "since": lease["since"],
                                "until": until, "firmware_left": None})
            dev["firmware"] = {"desc": None, "by": lease["holder"], "at": until,
                               "note": "lease expired without a release: unknown"}
            dev["lease"] = None
            dev["free_since"] = until
            changed = True
        queue = dev.get("queue") or []
        alive = [q for q in queue if now < float(q["expires"])]
        if len(alive) != len(queue):
            dev["queue"] = alive
            changed = True
        return changed

    @staticmethod
    def _history(dev: dict, entry: dict) -> None:
        hist = dev.setdefault("history", [])
        hist.append(entry)
        del hist[:-HISTORY_N]

    @staticmethod
    def _reserved_for(dev: dict, now: float) -> tuple[str, float] | None:
        """The queue head a just-freed board is held for, and until when."""
        if dev.get("lease") is not None or not dev.get("queue"):
            return None
        free_since = dev.get("free_since")
        if free_since is None:
            return None
        until = float(free_since) + HANDOFF_S
        if now >= until:
            return None
        return str(dev["queue"][0]["holder"]), until

    def _in_use(self, key: str, dev: dict, now: float) -> BoardIds | None:
        """The board leased, or kept for the head of the queue, under ``key``."""
        if dev.get("lease") is not None:
            return _named_by(dev["lease"], key)
        if self._reserved_for(dev, now) is not None:
            return _named_by(dev["queue"][0], key)
        return None

    def _held(self, data: dict, board: BoardIds, holder: str) -> list[str]:
        """Where ``holder``'s lease on ``board`` is kept: one place, or two when its
        two sides were claimed apart. The place named after ``board`` comes first."""
        found = [k for k, dev in data["devices"].items()
                 if (dev.get("lease") or {}).get("holder") == holder
                 and board.is_board(_named_by(dev["lease"], k))]
        return sorted(found, key=lambda k: (k != board[0], k))

    def _rivals(self, data: dict, board: BoardIds, holder: str | None, now: float) -> list[str]:
        """Where a lease of somebody else, or a board kept for the head of a queue,
        stands between ``holder`` and ``board``. A holder is stopped on a board it
        has only by another lease on that same board, and of two sessions waiting in
        different queues the one who came first is not held up by the other."""
        mine = bool(holder and self._held(data, board, holder))
        waiting = min(((float(q["since"]), k) for k, dev in data["devices"].items()
                       for q in dev.get("queue") or []
                       if q["holder"] == holder and board.is_board(_named_by(q, k))), default=None)
        found = []
        for k, dev in data["devices"].items():
            lease = dev.get("lease")
            if lease is not None:
                named = _named_by(lease, k)
                stands = lease["holder"] != holder and (
                    board.is_board(named) if mine else board.may_be(named))
            else:
                stands = False
                if self._reserved_for(dev, now) is not None and not mine:
                    head = dev["queue"][0]
                    stands = (head["holder"] != holder and board.may_be(_named_by(head, k))
                              and not (waiting and waiting < (float(head["since"]), k)))
            if stands:
                found.append(k)
        return sorted(found, key=lambda k: (k != board[0], k))

    @staticmethod
    def _leave_queues(data: dict, board: BoardIds, holder: str) -> list[str]:
        """Drop ``holder``'s places in line for ``board``; where they were."""
        left = []
        for k, dev in data["devices"].items():
            queue = dev.get("queue") or []
            kept = [q for q in queue
                    if q["holder"] != holder or not board.is_board(_named_by(q, k))]
            if len(kept) != len(queue):
                dev["queue"] = kept
                left.append(k)
        return left

    @staticmethod
    def _gather_queue(data: dict, key: str, board: BoardIds) -> None:
        """Whoever waits for ``board`` under another, free id waits under ``key`` now."""
        here = data["devices"][key]
        queue = here["queue"]
        for k, dev in data["devices"].items():
            if k == key or dev.get("lease") is not None:
                continue
            kept = []
            for q in dev.get("queue") or []:
                named = _named_by(q, k)
                if board.may_be(named):
                    queue.append({**q, "ids": list(named), "own": sorted(named.own)})
                else:
                    kept.append(q)
            dev["queue"] = kept
        line: list[dict] = []
        for q in sorted(queue, key=lambda q: float(q["since"])):
            named = _named_by(q, key)
            if not any(p["holder"] == q["holder"] and named.is_board(_named_by(p, key))
                       for p in line):
                line.append(q)
        here["queue"] = line

    @staticmethod
    def _grant(dev: dict, board: BoardIds, holder: str, purpose: str, ttl: float,
               now: float) -> None:
        dev["lease"] = {"holder": holder, "purpose": purpose, "since": now, "ttl_s": ttl,
                        "renewed": now, "expires": now + ttl,
                        "ids": list(board), "own": sorted(board.own)}
        dev["free_since"] = None

    def _take(self, data: dict, key: str, board: BoardIds, holder: str, now: float) -> None:
        """End what is in the way under ``key``."""
        dev = self._dev(data, key)
        lease, reserved = dev["lease"], self._reserved_for(dev, now)
        if lease is not None:
            over = lease["holder"]
            self._history(dev, {"kind": "taken", "holder": over,
                                "purpose": lease.get("purpose", ""),
                                "since": lease["since"], "until": now,
                                "by": holder, "firmware_left": None})
        else:
            assert reserved is not None
            self._history(dev, {"kind": "force", "holder": holder, "over": reserved[0],
                                "op": "bench.claim", "at": now})
            over = f"{reserved[0]} (queue head)"
        self._log(f"bench: {holder} force-claimed {board[0]} from {over}")
        dev["lease"] = dev["free_since"] = None

    @staticmethod
    def _vacate(dev: dict, now: float) -> None:
        dev["lease"] = None
        dev["free_since"] = now

    @staticmethod
    def _touch(lease: dict, now: float, ttl: float | None = None) -> bool:
        if ttl is not None:
            lease["ttl_s"] = ttl
        target = now + float(lease["ttl_s"])
        if ttl is None and target - float(lease["expires"]) < _RENEW_SLACK_S:
            return False
        lease["expires"] = target
        lease["renewed"] = now
        return True

    # ----------------------------------------------------------------- views

    @staticmethod
    def _lease_view(lease: dict | None, now: float) -> dict | None:
        if lease is None:
            return None
        return {**lease, "since_at": _hhmm(lease["since"]), "expires_at": _hhmm(lease["expires"]),
                "expires_in_s": round(float(lease["expires"]) - now, 1)}

    def _device_view(self, device: str, dev: dict, now: float, history: int) -> dict:
        reserved = self._reserved_for(dev, now)
        queue = [{**q, "position": i + 1, "since_at": _hhmm(q["since"])}
                 for i, q in enumerate(dev.get("queue") or [])]
        view: dict[str, Any] = {
            "device": device,
            "lease": self._lease_view(dev.get("lease"), now),
            "queue": queue,
            "firmware": dev.get("firmware"),
            "history": list(dev.get("history") or [])[-history:] if history > 0 else [],
        }
        if reserved is not None:
            view["reserved_for"] = {"holder": reserved[0], "until": reserved[1],
                                    "until_at": _hhmm(reserved[1])}
        return view

    @staticmethod
    def _busy_message(device: str, lease: dict, now: float) -> str:
        purpose = f" ({lease['purpose']})" if lease.get("purpose") else ""
        return (f"{device} is claimed by {lease['holder']}{purpose} since "
                f"{_hhmm(lease['since'])[-5:]}; the lease runs to {_hhmm(lease['expires'])[-5:]} "
                f"(in {_mins(float(lease['expires']) - now)}) unless renewed")

    # ----------------------------------------------------------------- operations

    def claim(self, device: str | Sequence[str], holder: str, purpose: str = "",
              ttl_s: float | None = None, *, force: bool = False) -> dict:
        """Take the board, or join the queue behind whoever has it.

        Claiming again while holding renews (and may change ttl/purpose);
        claiming again while queued keeps the place and refreshes it.
        ``force`` takes the board from the current holder; that is logged.
        """
        board = _board(device)
        holder = _text(holder, "holder")
        purpose = _text(purpose, "purpose", required=False)
        ttl = _ttl(ttl_s)
        with self._txn() as (data, now, dirty):
            forced = self._other_guard(data, board, holder, "bench.claim", now, force=force)
            dirty[0] = True
            rivals = self._rivals(data, board, holder, now)
            granted = force or not rivals
            if granted:
                for k in rivals:
                    self._take(data, k, board, holder, now)
                held = self._held(data, board, holder)
                for k in held:
                    lease = data["devices"][k]["lease"]
                    self._touch(lease, now, ttl)
                    if purpose:
                        lease["purpose"] = purpose
                    own = set(_named_by(lease, k).own) | board.own
                    lease.update(ids=sorted(own | set(board)), own=sorted(own))
                key = held[0] if held else board[0]
                dev = self._dev(data, key)
                if not held:
                    self._grant(dev, board, holder, purpose, ttl, now)
                self._leave_queues(data, board, holder)
                self._gather_queue(data, key, board)
            else:
                key = rivals[0]
                dev = self._dev(data, key)
                entry = next((q for q in dev["queue"] if q["holder"] == holder
                              and board.is_board(_named_by(q, key))), None)
                if entry is None:
                    entry = {"holder": holder, "purpose": purpose, "since": now, "ttl_s": ttl}
                    dev["queue"].append(entry)
                elif purpose:
                    entry["purpose"] = purpose
                entry.update(ttl_s=ttl, seen=now, expires=now + QUEUE_TTL_S,
                             ids=list(board), own=sorted(board.own))
                pos = dev["queue"].index(entry) + 1
            if forced:
                dev["lease"]["claimed_over"] = [*dev["lease"].get("claimed_over", []),
                                                *map(self._other_id, forced)]
            view = self._device_view(key, dev, now, history=0)
        out: dict[str, Any] = {"granted": granted, "holder": holder, **view}
        if granted:
            lv = view["lease"]
            out["message"] = (f"{holder} holds {key} until {lv['expires_at'][-5:]} "
                              f"(in {_mins(lv['expires_in_s'])}); every board op renews it")
        else:
            out["position"] = pos
            if view["lease"] is not None:
                out["message"] = (self._busy_message(key, dev["lease"], now)
                                  + f"; you are #{pos} in the queue")
            else:
                r = view["reserved_for"]
                out["message"] = (f"{key} is free but held for {r['holder']} (first in the "
                                  f"queue) until {r['until_at'][-5:]}; you are #{pos}")
        return out

    def renew(self, device: str | Sequence[str], holder: str, ttl_s: float | None = None) -> dict:
        """Push the expiry of ``holder``'s lease out to now + ttl."""
        board = _board(device)
        holder = _text(holder, "holder")
        with self._txn() as (data, now, dirty):
            held = self._held(data, board, holder)
            if not held:
                self._refuse_no_lease(data, board, holder, now, op="bench.renew")
            for k in held:
                lease = data["devices"][k]["lease"]
                self._touch(lease, now, _ttl(ttl_s) if ttl_s is not None
                            else float(lease["ttl_s"]))
            dirty[0] = True
            return {"renewed": True,
                    **self._device_view(held[0], self._dev(data, held[0]), now, history=0)}

    def release(self, device: str | Sequence[str], holder: str, firmware_left: str | None = None,
                *, force: bool = False) -> dict:
        """Give the board back. ``firmware_left`` says what is on it now.

        A queued holder that releases leaves the queue. ``force`` releases
        somebody else's lease (a session that died holding it), one per call; logged.
        """
        board = _board(device)
        holder = _text(holder, "holder")
        fw = _text(firmware_left, "firmware_left", required=False) or None
        with self._txn() as (data, now, dirty):
            ending = self._held(data, board, holder)
            if not ending and force:
                # Not one that is only in the way: that board may be another.
                leases = {k: data["devices"][k]["lease"]
                          for k in self._rivals(data, board, holder, now)}
                ending = [k for k, lease in leases.items() if lease is not None
                          and board.is_board(_named_by(lease, k))][:1]
            for k in ending:
                dev = self._dev(data, k)
                lease = dev["lease"]
                kind = "released" if lease["holder"] == holder else "forced-release"
                entry = {"kind": kind, "holder": lease["holder"],
                         "purpose": lease.get("purpose", ""), "since": lease["since"],
                         "until": now, "firmware_left": fw}
                if kind == "forced-release":
                    entry["by"] = holder
                    self._log(f"bench: {holder} force-released {k} from {lease['holder']}")
                self._history(dev, entry)
                dev["firmware"] = {"desc": fw, "by": holder, "at": now}
                if fw is None:
                    dev["firmware"]["note"] = "released without saying: unknown"
                self._vacate(dev, now)
            released = bool(ending)
            keys = ending or self._leave_queues(data, board, holder)
            if not keys:
                self._refuse_no_lease(data, board, holder, now, op="bench.release",
                                      hint="force=true releases a lease whose holder is gone "
                                           "(logged)")
            dirty[0] = True
            view = self._device_view(keys[0], self._dev(data, keys[0]), now, history=1)
        return {"released": released, "left_queue": not released, **view}

    def check(self, device: str | Sequence[str], holder: str | None, op: str, *,
              force: bool = False) -> dict:
        """May ``holder`` touch ``device`` now? Raises BENCH_BUSY when not.

        Free board: yes (nothing is claimed, nobody is waiting for it). The
        holder: yes, and the lease is renewed. ``force``: yes, logged.
        """
        board = _board(device)
        holder = (holder or "").strip() or None
        if self.mode == "off":
            return {"allowed": True, "device": board[0], "mode": "off"}
        with self._txn() as (data, now, dirty):
            if self._other_guard(data, board, holder, op, now, force=force):
                dirty[0] = True
            out: dict[str, Any] = {"allowed": True, "device": board[0], "lease": None}
            rivals = self._rivals(data, board, holder, now)
            if not rivals:
                if holder is not None:
                    dirty[0] |= self._touch_all(data, board, holder, now)
                    held = self._held(data, board, holder)
                    if held:
                        out["lease"] = self._lease_view(data["devices"][held[0]]["lease"], now)
                return out
            first = self._dev(data, rivals[0])
            out["lease"] = self._lease_view(first["lease"], now)
            if force:
                for k in rivals:
                    dev = self._dev(data, k)
                    over = (dev["lease"]["holder"] if dev["lease"] is not None
                            else self._reserved_for(dev, now)[0])  # type: ignore[index]
                    self._history(dev, {"kind": "force", "holder": holder or "?", "over": over,
                                        "op": op, "at": now})
                    self._log(f"bench: {holder or 'an anonymous caller'} forced {op} on "
                              f"{board[0]} held by {over}")
                dirty[0] = True
                return {**out, "forced": True}
            if self.mode == "warn":
                try:
                    self._refuse(rivals[0], first, holder, now, op=op)
                except HilError as e:
                    self._log(f"bench (warn only): {e.message}")
                    return {**out, "warning": e.message}
            self._refuse(rivals[0], first, holder, now, op=op)
        raise AssertionError("unreachable")  # pragma: no cover

    def check_all(self, holder: str | None, op: str, *, force: bool = False) -> dict:
        """``check`` against every device that has a lease: for ops (an ST-Link
        flash) that cannot say which board they will touch."""
        with self._txn() as (data, now, _dirty):
            devices = sorted({*data["devices"], *self._other_leases(now)})
        results = [self.check(d, holder, op, force=force) for d in devices]
        return {"allowed": True, "devices": results}

    def _touch_all(self, data: dict, board: BoardIds, holder: str, now: float) -> bool:
        """Renew ``holder``'s lease on ``board``; when it has none, those that may be on it.
        A second board's lease must run out when only the first is used."""
        leases = [data["devices"][k]["lease"] for k in self._held(data, board, holder)] or [
            dev["lease"] for k, dev in data["devices"].items()
            if (dev.get("lease") or {}).get("holder") == holder
            and board.may_be(_named_by(dev["lease"], k))]
        changed = False
        for lease in leases:
            changed |= self._touch(lease, now)
        return changed

    def touch(self, device: str | Sequence[str], holder: str | None) -> None:
        """Renew ``holder``'s lease if it has one; otherwise nothing. Never raises."""
        if not holder:
            return
        board = _board(device)
        try:
            with self._txn() as (data, now, dirty):
                dirty[0] |= self._touch_all(data, board, holder, now)
        except OSError as e:
            self._log(f"bench: renewing {holder} on {board[0]}: {e}")

    def lease_on(self, device: str | Sequence[str], holder: str) -> dict | None:
        """The lease that decides whether ``holder`` may use the board: the one in
        its way, else its own, else None."""
        board = _board(device)
        with self._txn() as (data, now, _dirty):
            for k in [*self._rivals(data, board, holder, now), *self._held(data, board, holder)]:
                lease = data["devices"][k].get("lease")
                if lease is not None:
                    return self._lease_view(lease, now)
        return None

    def status(self, device: str | Sequence[str] | None = None, history: int = 10) -> dict:
        with self._txn() as (data, now, _dirty):
            if device is None:
                names = sorted(data["devices"])
            else:
                # What refuses an op on the board comes first, under whichever id it is kept.
                board = _board(device)
                names = [k for k, dev in data["devices"].items()
                         if (named := self._in_use(k, dev, now)) and board.may_be(named)]
                names.sort(key=lambda k: (k != board[0], k))
                if board[0] not in names and (board[0] in data["devices"] or not names):
                    names.append(board[0])
            # _dev() may add an empty entry for an unknown device; nothing is written back.
            devices = [self._device_view(n, self._dev(data, n), now, history) for n in names]
        out: dict[str, Any] = {"now": now, "now_at": _hhmm(now), "path": str(self.path),
                               "shared": locks.is_shared(self.path.parent), "devices": devices}
        if self.other_path is not None:
            out["other_table"] = {
                "path": str(self.other_path),
                "leases": [{"device": n, **(self._lease_view(lease, now) or {})}
                           for n, lease in sorted(self._other_leases(now).items())
                           if device is None or _board(device).may_be(_named_by(lease, n))]}
        return out

    def known_devices(self) -> list[str]:
        with self._txn() as (data, _now, _dirty):
            return sorted(data["devices"])

    # ----------------------------------------------------------------- errors

    def _refuse_no_lease(self, data: dict, board: BoardIds, holder: str, now: float, *,
                         op: str, hint: str | None = None) -> None:
        for k in self._rivals(data, board, holder, now):
            if data["devices"][k].get("lease") is not None:
                self._refuse(k, data["devices"][k], holder, now, op=op, hint=hint)
        others = [k for k, dev in sorted(data["devices"].items())
                  if (dev.get("lease") or {}).get("holder") == holder]
        raise HilError(BAD_ARGS, f"{holder} holds no lease on {board[0]} and is not queued for it",
                       hint=(f"it holds {', '.join(others)}" if others
                             else "claim it again: it expired, was released, or is in another "
                                  "table (bench.status names the one read)"), device=board[0])

    def _refuse(self, device: str, dev: dict, holder: str | None, now: float, *, op: str,
                hint: str | None = None) -> None:
        lease = dev.get("lease")
        queue = [q["holder"] for q in dev.get("queue") or []]
        if lease is not None:
            msg = self._busy_message(device, lease, now)
            owner = lease["holder"]
            details: dict[str, Any] = {"holder": owner, "purpose": lease.get("purpose", ""),
                                       "since": lease["since"], "expires": lease["expires"],
                                       "expires_in_s": round(float(lease["expires"]) - now, 1)}
        else:
            reserved = self._reserved_for(dev, now)
            assert reserved is not None
            owner = reserved[0]
            msg = (f"{device} is free but held for {owner}, first in the queue, until "
                   f"{_hhmm(reserved[1])[-5:]} (in {_mins(reserved[1] - now)})")
            details = {"holder": owner, "reserved_until": reserved[1]}
        who = f"you ({holder})" if holder else "this caller (no holder given)"
        raise HilError(
            BENCH_BUSY, f"{msg}; {who} may not run {op}",
            hint=hint or ("claim it to join the queue (crosspad_bench_claim / `crosspad-hil "
                          "bench claim`), crosspad_bench_status shows the queue; force=true "
                          f"overrides and is logged in {device}'s history"),
            device=device, op=op, queue=queue, caller=holder, **details)

    # ----------------------------------------------------------------- markdown

    def _write_md(self, data: dict, now: float) -> None:
        if self.md_path is None:
            return
        try:
            views = [self._device_view(n, data["devices"][n], now, history=8)
                     for n in sorted(data["devices"])]
            write_markdown(self.md_path, {"now": now, "now_at": _hhmm(now), "devices": views})
        except OSError as e:
            self._log(f"bench: writing {self.md_path}: {e}")


# --------------------------------------------------------------------------- markdown view

def render_markdown(status: dict) -> str:
    """The status as the human-readable block BENCH.md carries between its markers."""
    lines = [f"_Generated by crosspad-hil from the bench lease at {status['now_at']}; "
             "do not edit by hand._", ""]
    if status.get("path"):
        kind = "shared by every account at this bench" if status.get("shared") \
            else "this user's own"
        lines += [f"Lease table: {status['path']} ({kind})", ""]
    other = status.get("other_table") or {}
    for lv in other.get("leases") or []:
        purpose = f" — {lv['purpose']}" if lv.get("purpose") else ""
        lines += [f"**Also claimed outside this table:** {lv['device']} by {lv['holder']}"
                  f"{purpose}, lease to {lv['expires_at']}, in {other['path']} (a session "
                  "that does not use the shared dir; board commands are refused until it ends)",
                  ""]
    if not status["devices"]:
        lines.append("No board has been claimed yet.")
    for d in status["devices"]:
        lines.append(f"### {d['device']}")
        lines.append("")
        fw = d.get("firmware")
        if fw:
            desc = fw.get("desc") or fw.get("note") or "unknown"
            lines.append(f"On the board: {desc} (left by {fw.get('by')}, {_hhmm(fw.get('at'))})")
            lines.append("")
        lines.append("**Now**")
        lines.append("")
        lv = d.get("lease")
        if lv:
            purpose = f" — {lv['purpose']}" if lv.get("purpose") else ""
            lines.append(f"- {lv['holder']}{purpose}; since {lv['since_at']}, "
                         f"lease to {lv['expires_at']}")
        elif d.get("reserved_for"):
            r = d["reserved_for"]
            lines.append(f"- free, held for {r['holder']} until {r['until_at']}")
        else:
            lines.append("- free")
        lines.append("")
        lines.append("**Queue**")
        lines.append("")
        if d["queue"]:
            for q in d["queue"]:
                purpose = f" — {q['purpose']}" if q.get("purpose") else ""
                lines.append(f"{q['position']}. {q['holder']}{purpose} (since {q['since_at']})")
        else:
            lines.append("- empty")
        lines.append("")
        lines.append("**History**")
        lines.append("")
        if d["history"]:
            for h in reversed(d["history"]):
                lines.append("- " + _history_line(h))
        else:
            lines.append("- none")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _history_line(h: dict) -> str:
    kind = h.get("kind")
    if kind in ("force",):
        return f"{_hhmm(h.get('at'))} {h.get('holder')} forced {h.get('op')} over {h.get('over')}"
    fw = h.get("firmware_left")
    left = f"; left: {fw}" if fw else "; left: unknown"
    by = f" by {h['by']}" if h.get("by") else ""
    purpose = f" ({h['purpose']})" if h.get("purpose") else ""
    return (f"{_hhmm(h.get('until'))} {h.get('holder')}{purpose}: {kind}{by}"
            f" (held since {_hhmm(h.get('since'))[-5:]}){left}")


def write_markdown(path: Path | str, status: dict) -> None:
    """Replace the block between ``MD_BEGIN``/``MD_END`` in ``path`` (append one when
    the file has none), leaving the human-written text around it alone."""
    path = Path(path)
    block = f"{MD_BEGIN}\n{render_markdown(status)}{MD_END}"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        text = ""
    start, end = text.find(MD_BEGIN), text.find(MD_END)
    if start != -1 and end > start:
        new = text[:start] + block + text[end + len(MD_END):]
    else:
        new = (text.rstrip("\n") + "\n\n" if text else "") + block + "\n"
    if new != text:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(new, encoding="utf-8")
        os.replace(tmp, path)
