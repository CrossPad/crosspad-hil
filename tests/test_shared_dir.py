"""$CROSSPAD_HIL_SHARED_DIR: one lock dir, hub socket, bench lease and pins
journal for every account at the bench, trusted as a group's directory."""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from crosspad_hil import audio_nodes, bench, hub_ipc, locks, pins
from crosspad_hil.errors import ENV, PORT_BUSY, HilError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX groups and modes")


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """A shared root as an administrator sets it up: setgid, a group of ours, 2770.
    The umask is made strict so a mode that is only right by luck shows."""
    root = tmp_path / "crosspad-bench"
    root.mkdir()
    os.chmod(root, 0o2770)
    monkeypatch.setenv(locks.SHARED_ENV, str(root))
    for var in (bench.BENCH_ENV, pins.PINS_ENV):
        monkeypatch.delenv(var, raising=False)
    old = os.umask(0o077)
    try:
        yield root
    finally:
        os.umask(old)


def _mode(path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def test_defaults_move_into_the_shared_dir(shared):
    assert locks.default_lock_dir() == shared / "run"
    assert bench.default_bench_path() == shared / "bench.json"
    assert pins.default_path() == shared / "pins.json"


def test_without_the_variable_everything_stays_per_user(tmp_path, monkeypatch):
    monkeypatch.delenv(locks.SHARED_ENV, raising=False)
    assert locks.default_lock_dir() == locks.user_lock_dir()
    assert not locks.is_shared(tmp_path)
    assert locks.file_mode(tmp_path) == 0o600


def test_audio_default_holds_never_go_to_the_shared_dir(shared):
    assert audio_nodes._hold_dir(None).parent == locks.user_lock_dir()


def test_subdir_is_made_setgid_and_group_writable(shared):
    d = locks.shared_dir(shared / "run")
    assert _mode(d) == 0o2770


@pytest.mark.parametrize("mode,why", [(0o2777, "open to others"),
                                      (0o0770, "not setgid"),
                                      (0o2750, "not setgid and group-writable")])
def test_a_root_set_up_wrong_is_refused(shared, mode, why):
    os.chmod(shared, mode)
    with pytest.raises(HilError) as e:
        locks.shared_dir(shared / "run")
    assert e.value.code == ENV
    assert why in str(e.value)


def test_a_link_as_root_is_refused(shared, tmp_path, monkeypatch):
    link = tmp_path / "link"
    link.symlink_to(shared)
    monkeypatch.setenv(locks.SHARED_ENV, str(link))
    with pytest.raises(HilError):
        locks.shared_dir(link)


def test_a_missing_root_is_refused_not_made(shared, monkeypatch):
    monkeypatch.setenv(locks.SHARED_ENV, str(shared / "nope"))
    with pytest.raises(HilError) as e:
        locks.shared_dir(shared / "nope" / "run")
    assert "missing" in str(e.value)
    assert not (shared / "nope").exists()


def test_port_lock_file_is_the_groups(shared):
    lock = locks.PortLock("/dev/ttyACM9", "test")
    lock.acquire()
    try:
        assert lock.path.parent == shared / "run"
        assert _mode(lock.path) == 0o660
        with pytest.raises(HilError) as e:
            locks.PortLock("/dev/ttyACM9", "other").acquire()
        assert e.value.code == PORT_BUSY
    finally:
        lock.release()
    assert not lock.path.exists()


def test_bench_lease_files_are_the_groups(shared):
    b = bench.Bench()
    b.claim(holder="ci", device="dev_1")
    assert _mode(shared / "bench.json") == 0o660
    assert _mode(shared / "bench.json.lock") == 0o660


def test_pins_journal_is_the_groups(shared):
    pins.record("dev_1", pins.IN2, 0)
    assert _mode(shared / "pins.json") == 0o660


def test_hub_socket_and_endpoint_are_the_groups(shared):
    srv = hub_ipc.Server(lambda session, req: {"ok": 1}, use_unix=True)
    srv.start()
    try:
        run = shared / "run"
        assert _mode(run / hub_ipc.SOCKET_NAME) == 0o660
        assert _mode(hub_ipc.endpoint_file()) == 0o660
        conn = hub_ipc.Connection.open(client="t", purpose="test")
        try:
            assert conn.call("echo") == {"ok": 1}
        finally:
            conn.close()
    finally:
        srv.stop()


def test_a_shared_file_open_to_others_is_not_trusted(shared):
    st = os.stat_result((stat.S_IFREG | 0o666, 0, 0, 1, os.getuid() + 1, os.getegid(),
                         0, 0, 0, 0))
    assert not locks.trusted_file(st)
    st_ok = os.stat_result((stat.S_IFREG | 0o660, 0, 0, 1, os.getuid() + 1, os.getegid(),
                            0, 0, 0, 0))
    assert locks.trusted_file(st_ok)


def test_a_link_planted_as_the_lease_lock_is_refused_and_its_target_untouched(shared, tmp_path):
    mine = tmp_path / "mine.txt"
    mine.write_text("private")
    os.chmod(mine, 0o600)
    (shared / "bench.json.lock").symlink_to(mine)
    with pytest.raises(HilError) as e:
        bench.Bench().claim(holder="ci", device="dev_1")
    assert e.value.code == ENV
    assert _mode(mine) == 0o600 and mine.read_text() == "private"


def test_a_link_planted_as_the_lease_is_not_read(shared, tmp_path):
    mine = tmp_path / "secret.json"
    mine.write_text('{"version": 1, "devices": {}}')
    (shared / "bench.json").symlink_to(mine)
    with pytest.raises(HilError):
        bench.Bench().claim(holder="ci", device="dev_1")


def test_a_hard_link_planted_as_the_lease_lock_is_refused(shared, tmp_path):
    mine = shared / "elsewhere"
    mine.write_text("")
    os.link(mine, shared / "bench.json.lock")
    with pytest.raises(HilError):
        bench.Bench().claim(holder="ci", device="dev_1")


def test_the_hub_is_never_spawned_from_the_shared_dir(shared, monkeypatch):
    from crosspad_hil import hub_link
    seen = {}
    monkeypatch.setattr(hub_link.subprocess, "Popen",
                        lambda argv, **kw: seen.setdefault("cwd", kw["cwd"]))
    hub_link._spawn_hub()
    assert seen["cwd"] == str(locks.user_lock_dir())
    assert not locks.is_shared(Path(seen["cwd"]))
