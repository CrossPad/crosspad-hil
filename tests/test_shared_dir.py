"""$CROSSPAD_HIL_SHARED_DIR: one lock dir, hub socket, bench lease and pins
journal for every account at the bench, trusted as a group's directory."""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from crosspad_hil import audio_nodes, bench, hub_ipc, locks, pins
from crosspad_hil.devices import discover, select
from crosspad_hil.errors import ENV, PORT_BUSY, HilError
from tests.test_devices import backends, esp_cdc, stm_vcp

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


# --------------------------------------------------------------------------- one table per bench

@pytest.fixture
def well_known(tmp_path, monkeypatch):
    """The machine has the README's shared root; this process has no variable."""
    root = tmp_path / "var-lib-crosspad-bench"
    root.mkdir()
    os.chmod(root, 0o2770)
    monkeypatch.setattr(locks, "DEFAULT_SHARED_DIR", root)
    monkeypatch.delenv(locks.SHARED_ENV, raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    for var in (bench.BENCH_ENV, pins.PINS_ENV):
        monkeypatch.delenv(var, raising=False)
    return root


def test_a_process_without_the_variable_uses_the_machines_shared_dir(well_known):
    assert locks.shared_root() == well_known
    assert locks.shared_root_source() == "default"
    assert bench.default_bench_path() == well_known / "bench.json"
    assert locks.default_lock_dir() == well_known / "run"
    assert pins.default_path() == well_known / "pins.json"


def test_the_variable_wins_over_the_machines_shared_dir(well_known, shared):
    assert locks.shared_root() == shared
    assert locks.shared_root_source() == "env"


@pytest.mark.parametrize("value", ["off", "none", "0", " OFF "])
def test_off_keeps_this_users_own_state(well_known, monkeypatch, value):
    monkeypatch.setenv(locks.SHARED_ENV, value)
    assert locks.shared_root() is None
    assert locks.shared_root_source() == "off"
    assert bench.default_bench_path() == bench.user_bench_path()
    assert locks.default_lock_dir() == locks.user_lock_dir()


def test_a_session_outside_the_group_is_told_how_to_join(well_known, monkeypatch):
    monkeypatch.setattr(locks, "_our_gids", lambda: {-1})
    with pytest.raises(HilError) as e:
        bench.Bench().status()
    assert e.value.code == ENV
    assert "is not one of this user's" in e.value.message
    assert "sg " in e.value.hint and "log in again" in e.value.hint


def _old_session_claims(holder="vscode-guireg", device="dev_1", ttl_s=1800.0):
    """A process that never saw the shared dir: its lease is in the user's table."""
    old = bench.Bench(bench.user_bench_path())
    assert old.claim(device, holder, "rc check", ttl_s)["granted"]
    return old


def test_a_lease_in_the_users_own_table_refuses_the_shared_one(shared, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _old_session_claims()
    b = bench.Bench()
    assert b.path == shared / "bench.json"
    with pytest.raises(HilError) as e:
        b.claim("dev_1", "nightly", "explorer")
    assert e.value.code == "BENCH_BUSY"
    assert "vscode-guireg" in e.value.message
    assert str(bench.user_bench_path()) in e.value.message
    with pytest.raises(HilError) as e:
        b.check("dev_1", "nightly", "cdc")
    assert e.value.code == "BENCH_BUSY"
    with pytest.raises(HilError):
        b.check("dev_1", None, "cdc")
    with pytest.raises(HilError):
        b.check_all("nightly", "flash.stm")
    # nothing of it was written into the shared table
    assert b.status("dev_1")["devices"][0]["lease"] is None
    # another board, and the same holder, are not refused
    assert b.check("dev_2", "nightly", "cdc")["allowed"]
    assert b.check("dev_1", "vscode-guireg", "cdc")["allowed"]


def test_the_refusal_ends_with_the_other_lease(shared, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    old = _old_session_claims()
    b = bench.Bench()
    with pytest.raises(HilError):
        b.check("dev_1", "nightly", "cdc")
    old.release("dev_1", "vscode-guireg", "v1.2.2-rc1")
    assert b.claim("dev_1", "nightly")["granted"]


def test_an_expired_lease_in_the_other_table_refuses_nothing(shared, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _old_session_claims(ttl_s=60.0)
    now = [0.0]
    import time as _time
    b = bench.Bench(clock=lambda: _time.time() + now[0])
    with pytest.raises(HilError):
        b.check("dev_1", "nightly", "cdc")
    now[0] = 120.0
    assert b.check("dev_1", "nightly", "cdc")["allowed"]


def test_force_over_the_other_table_is_written_into_the_history(shared, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _old_session_claims()
    b = bench.Bench()
    assert b.check("dev_1", "nightly", "ota", force=True)["allowed"]
    assert b.claim("dev_1", "nightly", force=True)["granted"]
    hist = b.status("dev_1")["devices"][0]["history"]
    assert [h["kind"] for h in hist] == ["force", "force"]
    assert all("vscode-guireg" in h["over"] for h in hist)


def test_warn_mode_lets_the_op_through_and_says_so(shared, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _old_session_claims()
    said: list[str] = []
    b = bench.Bench(mode="warn", log=said.append)
    assert b.check("dev_1", "nightly", "cdc")["allowed"]
    assert any("vscode-guireg" in line for line in said)


def test_an_unreadable_other_table_refuses_nothing(shared, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    path = bench.user_bench_path()
    path.parent.mkdir(parents=True)
    path.write_text("{ not json", encoding="utf-8")
    assert bench.Bench().claim("dev_1", "nightly")["granted"]
    assert path.read_text(encoding="utf-8") == "{ not json"


def test_status_names_the_table_and_the_lease_outside_it(shared, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _old_session_claims()
    status = bench.Bench().status()
    assert status["path"] == str(shared / "bench.json") and status["shared"] is True
    assert status["other_table"]["leases"][0]["holder"] == "vscode-guireg"
    text = bench.render_markdown(status)
    assert f"Lease table: {shared / 'bench.json'} (shared by every account" in text
    assert "Also claimed outside this table:** dev_1 by vscode-guireg" in text


def test_a_per_user_bench_has_no_other_table(tmp_path, monkeypatch):
    monkeypatch.delenv(locks.SHARED_ENV, raising=False)
    monkeypatch.delenv(bench.BENCH_ENV, raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    b = bench.Bench()
    assert b.path == bench.user_bench_path() and b.other_path is None
    status = b.status()
    assert status["shared"] is False and "other_table" not in status
    assert "this user's own" in bench.render_markdown(status)


def test_a_forced_claim_over_the_other_table_is_good_for_the_ops_after_it(shared, tmp_path,
                                                                          monkeypatch):
    """The board is the forcer's from there on, as after a forced claim over a
    lease of the same table -- until that other session claims it anew."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    old = _old_session_claims()
    b = bench.Bench()
    assert b.claim("dev_1", "nightly", force=True)["granted"]
    assert b.check("dev_1", "nightly", "cdc")["allowed"]
    assert b.claim("dev_1", "nightly", "still mine")["granted"]
    old.renew("dev_1", "vscode-guireg")
    assert b.check_all("nightly", "flash.stm")["allowed"]
    with pytest.raises(HilError):
        b.check("dev_1", "codex", "cdc")   # nobody else got anything by it
    old.release("dev_1", "vscode-guireg")
    old.claim("dev_1", "vscode-guireg", "a new test")
    with pytest.raises(HilError) as e:
        b.check("dev_1", "nightly", "cdc")
    assert e.value.code == "BENCH_BUSY"


def test_a_forced_op_alone_opens_nothing_after_it(shared, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _old_session_claims()
    b = bench.Bench()
    assert b.check("dev_1", "nightly", "ota", force=True)["allowed"]
    with pytest.raises(HilError):
        b.check("dev_1", "nightly", "cdc")


def test_renewing_a_lease_left_in_the_other_table_is_an_answer(shared, tmp_path, monkeypatch):
    """A daemon restarted onto the shared table finds its lease in the old one."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    _old_session_claims()
    b = bench.Bench()
    with pytest.raises(HilError) as e:
        b.renew("dev_1", "vscode-guireg")
    assert "claim" in e.value.hint
    assert b.claim("dev_1", "vscode-guireg")["granted"]


# --------------------------------------------------------------------------- one board, several ids

def _board_seen(*others):
    """The first board's lease ids: alone, or beside the ports in ``others``."""
    ports = {"esp1": esp_cdc("/dev/fake-acm0", "AAAA", "1-2:1.0"),
             "stm1": stm_vcp("/dev/fake-acm1", "STMA", "1-3:1.0"),
             "esp2": esp_cdc("/dev/fake-acm2", "BBBB", "1-4:1.0")}
    devs = discover(backends(serial=[ports[p] for p in ("esp1", *others)]))
    return select(devs, "/dev/fake-acm0").lease_ids()


@pytest.mark.parametrize("old_format", [True, False], ids=["one id", "every id"])
@pytest.mark.parametrize(("then", "now"), [
    (("stm1",), ("stm1", "esp2")),      # named after its console, then after its ESP port
    ((), ("stm1",)),                    # the other way round
], ids=["console paired then", "console paired now"])
def test_an_old_sessions_lease_refuses_the_board_under_its_other_id(
        shared, tmp_path, monkeypatch, then, now, old_format):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    before, after = _board_seen(*then), _board_seen(*now)
    assert before[0] != after[0]
    old = bench.Bench(bench.user_bench_path())
    old.claim(before[0] if old_format else before, "vscode-guireg")
    b = bench.Bench()
    for refused in (lambda: b.check(after, "nightly", "cdc"),
                    lambda: b.check(after, None, "cdc"),
                    lambda: b.claim(after, "nightly")):
        with pytest.raises(HilError) as e:
            refused()
        assert e.value.code == "BENCH_BUSY" and "vscode-guireg" in e.value.message
    assert b.check(after, "vscode-guireg", "cdc")["allowed"]
    (seen,) = b.status(after)["other_table"]["leases"]
    assert seen["device"] == before[0] and seen["holder"] == "vscode-guireg"
    assert b.status("dev_none")["other_table"]["leases"] == []

    assert b.claim(after, "nightly", force=True)["granted"]
    assert b.check(after, "nightly", "cdc")["allowed"]
    assert b.check_all("nightly", "flash.stm")["allowed"]
    with pytest.raises(HilError):
        b.check(after, "codex", "cdc")


def test_a_forced_claim_goes_over_every_old_lease_on_the_board(shared, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    paired = _board_seen("stm1")
    old = bench.Bench(bench.user_bench_path())
    for dev_id, holder in ((_board_seen()[0], "vscode-a"), (paired[0], "vscode-b")):
        assert old.claim(dev_id, holder)["granted"]
    b = bench.Bench()
    assert b.claim(paired, "nightly", force=True)["granted"]
    assert b.check(paired, "nightly", "cdc")["allowed"]
    kinds = [(h["kind"], h["over"].split(" ")[0]) for d in b.status()["devices"]
             for h in d["history"]]
    assert sorted(kinds) == [("force", "vscode-a"), ("force", "vscode-b")]
