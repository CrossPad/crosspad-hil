"""Cross-process port locks (spec §2.4, §4.3).

One lock file per port under ``$XDG_RUNTIME_DIR/crosspad-hil`` (or a per-user
temp dir), created with ``O_CREAT|O_EXCL`` so two processes cannot both win.

``$CROSSPAD_HIL_SHARED_DIR`` puts the locks (``<dir>/run``), the hub's socket,
the bench lease and the pins in one directory that several accounts on the
machine share -- a CI runner's user next to the person at the bench -- so each
sees the other's claims. That directory is trusted as a group's: setgid, owned
by a group this process is in, nothing for others. The trust boundary is that
group; whoever is in it can claim, release and drive the board.
The file holds ``{"pid", "purpose", "port", "ts"}`` so ``doctor`` and the
``PORT_BUSY`` error can say *who* has the port and *why*. A lock whose pid is
no longer alive is stale and reclaimed with a log line; no psutil needed.
"""
from __future__ import annotations

import getpass
import hashlib
import json
import logging
import os
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from crosspad_hil.errors import ENV, PORT_BUSY, HilError

_log = logging.getLogger("crosspad_hil.locks")

_RECLAIM_ATTEMPTS = 3


SHARED_ENV = "CROSSPAD_HIL_SHARED_DIR"
SHARED_DIR_MODE = 0o2770
SHARED_FILE_MODE = 0o660
PRIVATE_FILE_MODE = 0o600


# Where the README has an administrator make the shared root. A machine that
# has it is a shared bench for every process on it, whatever its environment:
# a session started before the variable reached its login would otherwise keep
# a lease, locks and a hub of its own that the rest never see.
DEFAULT_SHARED_DIR = Path("/var/lib/crosspad-bench")
# $CROSSPAD_HIL_SHARED_DIR values that mean "this user's own state, even here".
SHARED_OFF = ("off", "none", "0")


def shared_root() -> Path | None:
    """``$CROSSPAD_HIL_SHARED_DIR``; unset, ``DEFAULT_SHARED_DIR`` when this
    machine has it; None when the bench is one user's (no such directory, or
    the variable is one of ``SHARED_OFF``)."""
    env = os.environ.get(SHARED_ENV, "").strip()
    if env.lower() in SHARED_OFF:
        return None
    if env:
        return Path(env)
    if hasattr(os, "getuid") and DEFAULT_SHARED_DIR.is_dir():
        return DEFAULT_SHARED_DIR
    return None


def shared_root_source() -> str:
    """Why ``shared_root`` answers what it does: ``env``, ``default`` (the
    variable is unset and ``DEFAULT_SHARED_DIR`` exists), ``off`` or ``unset``."""
    env = os.environ.get(SHARED_ENV, "").strip()
    if env.lower() in SHARED_OFF:
        return "off"
    if env:
        return "env"
    return "default" if shared_root() is not None else "unset"


def is_shared(path: Path) -> bool:
    """True when ``path`` is the shared directory or lies under it (no link resolved)."""
    root = shared_root()
    if root is None or not hasattr(os, "getuid"):
        return False
    path = Path(os.path.abspath(path))
    root = Path(os.path.abspath(root))
    return path == root or root in path.parents


def file_mode(path: Path) -> int:
    """The mode a state file under ``path``'s directory is written with."""
    return SHARED_FILE_MODE if is_shared(path) else PRIVATE_FILE_MODE


def _our_gids() -> set[int]:
    return {os.getegid(), *os.getgroups()}


def _shared_dir_error(directory: Path, why: str, hint: str | None = None) -> HilError:
    return HilError(ENV, f"shared dir {directory} is not safe to trust: {why}",
                    hint=hint or (f"make it setgid, of a group this user is in, nothing for "
                                  f"others: sudo chgrp <group> {directory} && "
                                  f"sudo chmod 2770 {directory}"),
                    reason="unsafe_shared_dir", path=str(directory))


def _group_name(gid: int) -> str:
    try:
        import grp

        return grp.getgrgid(gid).gr_name
    except (ImportError, KeyError):
        return str(gid)


def _not_in_group_error(directory: Path, gid: int) -> HilError:
    """The directory is right and this process is not in its group: most often a
    session older than the user's membership (groups are read at login)."""
    name = _group_name(gid)
    return _shared_dir_error(
        directory, f"group {gid} is not one of this user's",
        hint=(f"this process is not in group {name}: log in again, or run the command as "
              f"sg {name} -c '<command>' (a user who is not a member yet: sudo usermod -aG "
              f"{name} <user>); {SHARED_ENV}=off keeps this user's own lease and locks, "
              "which the other sessions at this bench do not see"))


def shared_dir(directory: Path) -> Path:
    """``directory`` under ``$CROSSPAD_HIL_SHARED_DIR``, made if missing, as a
    real directory of a group this process is in, setgid and closed to others
    -- or HilError(ENV). The root itself is never made here: it is set up once
    by an administrator (see the README); its subdirectories are made by
    whichever member gets there first and inherit its group."""
    directory = Path(directory)
    root = shared_root()
    if root is None:
        raise _shared_dir_error(directory, f"${SHARED_ENV} is not set")
    if Path(os.path.abspath(directory)) != Path(os.path.abspath(root)):
        shared_dir(directory.parent)
        try:
            directory.mkdir()
        except FileExistsError:
            pass
        else:
            os.chmod(directory, SHARED_DIR_MODE)
    try:
        st = os.lstat(directory)
    except FileNotFoundError:
        raise _shared_dir_error(directory, "missing") from None
    if not stat.S_ISDIR(st.st_mode):
        raise _shared_dir_error(directory, "a link, or not a directory")
    if st.st_gid not in _our_gids():
        raise _not_in_group_error(directory, st.st_gid)
    if st.st_mode & stat.S_IRWXO:
        raise _shared_dir_error(directory, "open to others")
    if not st.st_mode & stat.S_ISGID or not st.st_mode & stat.S_IWGRP:
        raise _shared_dir_error(directory, "not setgid and group-writable")
    return directory


def trusted_file(st: os.stat_result) -> bool:
    """A file to read state from: ours in a private dir; in the shared dir any
    member's, never a link and never open to others."""
    if stat.S_ISLNK(st.st_mode):
        return False
    if st.st_uid == os.getuid():
        return True
    return is_shared_stat(st)


def open_shared(path: Path, flags: int, *, create: bool = False) -> int:
    """A descriptor of a regular file in the shared dir, never through a link
    or a second name: another member could otherwise point ``path`` at a file
    of this user's and have it read, written or chmod-ed with this user's
    rights. ``create`` makes it (0660) when missing; only a file this call
    made is chmod-ed. FileNotFoundError when missing and not ``create``."""
    fd = -1
    created = False
    if create:
        try:
            fd = os.open(str(path), flags | os.O_CREAT | os.O_EXCL | _NOFOLLOW,
                         SHARED_FILE_MODE)
            created = True
        except FileExistsError:
            pass
    if fd < 0:
        try:
            fd = os.open(str(path), flags | _NOFOLLOW)
        except OSError as e:
            if isinstance(e, FileNotFoundError):
                raise
            raise HilError(ENV, f"{path} is not safe to trust: {e.strerror}",
                           reason="unsafe_shared_file", path=str(path)) from None
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or not trusted_file(st):
        os.close(fd)
        raise HilError(ENV, f"{path} is not safe to trust: not a plain file of the group",
                       hint=f"remove {path}", reason="unsafe_shared_file", path=str(path))
    if created:
        os.fchmod(fd, SHARED_FILE_MODE)
    return fd


def read_text(path: Path) -> str:
    """``path``'s text; under the shared dir through ``open_shared``."""
    if not is_shared(path.parent):
        return Path(path).read_text(encoding="utf-8")
    with os.fdopen(open_shared(path, os.O_RDONLY), encoding="utf-8") as fh:
        return fh.read()


def is_shared_stat(st: os.stat_result) -> bool:
    return (shared_root() is not None and st.st_gid in _our_gids()
            and not st.st_mode & stat.S_IRWXO)


def user_lock_dir() -> Path:
    """This user's own runtime dir: ``$XDG_RUNTIME_DIR/crosspad-hil`` when set,
    else ``<tmp>/crosspad-hil-<uid>``. For state no other account may share
    (the desktop's audio defaults)."""
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        return Path(xdg) / "crosspad-hil"
    uid: str
    if hasattr(os, "getuid"):
        uid = str(os.getuid())
    else:
        try:
            uid = getpass.getuser()
        except Exception:  # noqa: BLE001 - no user database, nothing better to key on
            uid = "user"
    return Path(tempfile.gettempdir()) / f"crosspad-hil-{uid}"


def default_lock_dir() -> Path:
    """``<shared dir>/run`` on a shared bench (``shared_root``), else this
    user's own (``user_lock_dir``)."""
    root = shared_root()
    return root / "run" if root is not None else user_lock_dir()


def lock_file_name(port: str) -> str:
    """``sha1(port)[:12] + ".lock"`` — a port path is not a safe file name."""
    return hashlib.sha1(port.encode("utf-8")).hexdigest()[:12] + ".lock"


def pid_alive(pid: int) -> bool:
    """True when ``pid`` names a running process. POSIX: ``kill(pid, 0)``;
    Windows: ``OpenProcess`` with query-limited rights."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        import ctypes

        process_query_limited_information = 0x1000
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    except OverflowError:
        return False
    return True


# Never through a link: without $XDG_RUNTIME_DIR the lock dir is under the
# shared temp dir. 0 where the platform has no such flag (Windows).
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def private_lock_dir(directory: Path) -> Path:
    """`directory`, made if missing, as a real directory of this user that
    nobody else may write into -- or HilError(ENV).

    One this user owns but left group- or world-writable (made under umask
    0002 before this check) is narrowed to 0700. A link, or a directory
    somebody else owns, is refused: whoever owns it decides what a lock there
    says. Once it is ours and private nobody can swap it -- the temp dir is
    sticky and $XDG_RUNTIME_DIR is the user's own.
    """
    directory = Path(directory)
    if is_shared(directory):
        return shared_dir(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    try:
        directory.mkdir(mode=0o700)
    except FileExistsError:
        pass
    if not hasattr(os, "getuid"):
        return directory
    st = os.lstat(directory)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise HilError(ENV, f"lock dir {directory} is not this user's own directory",
                       hint=f"remove {directory} (a link, or made by another user) and retry")
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        os.chmod(directory, 0o700)
    return directory


def _read_holder(path: Path) -> dict[str, Any] | None:
    """Parse a lock file; None when missing, corrupt or a link."""
    try:
        fd = os.open(str(path), os.O_RDONLY | _NOFOLLOW)
        with os.fdopen(fd, encoding="utf-8") as fh:
            data = json.loads(fh.read())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("pid"), int):
        return None
    return data


class PortLock:
    """Exclusive, cross-process claim on one serial port path."""

    def __init__(self, port: str, purpose: str, lock_dir: Path | None = None) -> None:
        self.port = port
        self.purpose = purpose
        self.lock_dir = Path(lock_dir) if lock_dir is not None else default_lock_dir()
        self.path = self.lock_dir / lock_file_name(port)
        self._held = False

    # -- acquire / release -------------------------------------------------

    def acquire(self) -> None:
        """Create the lock file exclusively; reclaim a stale one; else PORT_BUSY."""
        if self._held:
            return
        private_lock_dir(self.lock_dir)
        payload = json.dumps(
            {"pid": os.getpid(), "purpose": self.purpose, "port": self.port, "ts": time.time()}
        )
        for _attempt in range(_RECLAIM_ATTEMPTS):
            try:
                fd = os.open(str(self.path),
                             os.O_CREAT | os.O_EXCL | os.O_WRONLY | _NOFOLLOW,
                             file_mode(self.lock_dir))
            except FileExistsError:
                holder = _read_holder(self.path)
                if holder is not None and pid_alive(int(holder["pid"])):
                    raise HilError(
                        PORT_BUSY,
                        f"{self.port} is held by pid {holder['pid']} "
                        f"({holder.get('purpose', '?')})",
                        hint=(
                            f"close that session, or if pid {holder['pid']} is not a "
                            f"crosspad-hil process delete {self.path}"
                        ),
                        pid=int(holder["pid"]),
                        purpose=str(holder.get("purpose", "")),
                        port=self.port,
                        lock_file=str(self.path),
                    ) from None
                # stale (dead pid) or corrupt: reclaim
                _log.warning(
                    "reclaiming stale lock %s (pid=%s purpose=%s)",
                    self.path,
                    None if holder is None else holder.get("pid"),
                    None if holder is None else holder.get("purpose"),
                )
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                continue
            if is_shared(self.lock_dir):
                os.fchmod(fd, SHARED_FILE_MODE)  # past the umask: the group reads it
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            self._held = True
            return
        raise HilError(
            PORT_BUSY,
            f"{self.port}: lock file {self.path} keeps reappearing",
            hint="another process is racing for this port; retry",
            port=self.port,
            lock_file=str(self.path),
            pid=0,
            purpose="",
        )

    def release(self) -> None:
        """Remove the lock file if this process wrote it. Idempotent."""
        holder = _read_holder(self.path)
        if holder is None:
            self._held = False
            return
        if holder["pid"] != os.getpid():
            self._held = False
            return
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        self._held = False

    def __enter__(self) -> PortLock:
        self.acquire()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()

    # -- inspection --------------------------------------------------------

    @staticmethod
    def holders(lock_dir: Path | None = None) -> list[dict]:
        """Every lock file in ``lock_dir`` as ``{port, pid, purpose, alive}``."""
        directory = Path(lock_dir) if lock_dir is not None else default_lock_dir()
        if not directory.is_dir():
            return []
        rows: list[dict] = []
        for path in sorted(directory.glob("*.lock")):
            holder = _read_holder(path)
            if holder is None:
                continue
            pid = int(holder["pid"])
            rows.append(
                {
                    "port": str(holder.get("port", "")),
                    "pid": pid,
                    "purpose": str(holder.get("purpose", "")),
                    "alive": pid_alive(pid),
                }
            )
        return rows
