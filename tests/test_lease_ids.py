"""Two honest sessions never both own one board; one board alone is as before."""
from __future__ import annotations

import pytest

from crosspad_hil import lease_ids
from crosspad_hil.bench import Bench
from crosspad_hil.card_hold import pause_permit
from crosspad_hil.devices import discover, select
from crosspad_hil.errors import HilError
from tests.test_devices import backends, esp_cdc, stm_vcp


def _ports(esp_serial="AAAA", stm=True):
    out = [esp_cdc("/dev/fake-acm0", esp_serial, "1-2:1.0")]
    if stm:
        out.append(stm_vcp("/dev/fake-acm1", "STMA", "1-3:1.0"))
    return out


def _second(esp_serial="BBBB"):
    return esp_cdc("/dev/fake-acm2", esp_serial, "1-4:1.0")


def _ids(ports, serial="AAAA"):
    devs = discover(backends(serial=ports))
    esp = next(d for d in devs if d.ports.cdc and d.ports.cdc.path == "/dev/fake-acm0")
    return lease_ids.ids_for(devs, esp.id)


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def bench(tmp_path):
    clock = Clock()
    b = Bench(tmp_path / "bench.json", clock=clock)
    b.clock = clock
    return b


def _refused(bench, ids, holder="second"):
    with pytest.raises(HilError) as e:
        lease_ids.check(bench, ids, holder, "cdc")
    assert e.value.code == "BENCH_BUSY"
    try:                                 # queued on the leased id, refused on another
        granted = lease_ids.claim(bench, ids, holder)["granted"]
    except HilError:
        granted = False
    assert not granted
    if any(q["holder"] == holder for d in bench.status(ids[0])["devices"] for q in d["queue"]):
        bench.release(ids[0], holder)                       # leave the queue again
    return True


def test_one_board_keeps_its_lease_under_the_id_it_had(bench) -> None:
    ids = _ids(_ports())
    assert discover(backends(serial=_ports()))[0].id == ids[0]
    assert lease_ids.claim(bench, ids, "first")["granted"]
    lease_ids.renew(bench, ids, "first")
    assert [d["device"] for d in bench.status()["devices"]] == [ids[0]]
    assert lease_ids.release(bench, ids, "first", "v1")["released"]
    assert lease_ids.claim(bench, ids, "second")["granted"]


@pytest.mark.parametrize("esp_serial", ["AAAA", "123456"], ids=["mac", "placeholder"])
def test_plugging_the_second_board_in_or_out_opens_nothing(bench, esp_serial) -> None:
    second = _second(esp_serial if esp_serial == "123456" else "BBBB")
    alone, both = _ports(esp_serial), [*_ports(esp_serial), second]

    assert lease_ids.claim(bench, _ids(alone), "first")["granted"]
    assert _refused(bench, _ids(both))
    bench.release(_ids(alone)[0], "first")

    assert lease_ids.claim(bench, _ids(both), "first")["granted"]
    assert _refused(bench, _ids(alone))


def test_the_holder_renews_and_releases_a_lease_left_under_another_id(bench) -> None:
    alone, both = _ports(), [*_ports(), _second()]
    lease_ids.claim(bench, _ids(alone), "first", ttl_s=100.0)
    bench.clock.t += 90
    lease_ids.renew(bench, _ids(both), "first", 100.0)          # asked under the ESP's id
    bench.clock.t += 90
    assert _refused(bench, _ids(alone))
    lease_ids.touch(bench, _ids(both), "first")                 # a long hold's keepalive
    bench.clock.t += 90
    assert _refused(bench, _ids(alone))
    assert lease_ids.claim(bench, _ids(both), "first")["granted"]
    assert len([d for d in bench.status()["devices"] if d["lease"]]) == 1
    assert lease_ids.release(bench, _ids(both), "first")["released"]
    assert lease_ids.claim(bench, _ids(alone), "second")["granted"]


def test_an_id_that_is_only_an_alias_finds_the_board(bench) -> None:
    ids = _ids(_ports())
    devs = discover(backends(serial=_ports()))
    for alias in ids[1:]:
        assert set(lease_ids.ids_for(devs, alias)) == set(ids)


def test_a_forced_release_takes_one_lease(bench) -> None:
    both = [*_ports(), _second()]
    ids = _ids(both)
    bench.claim(ids[0], "a")
    bench.claim(ids[1], "b")
    lease_ids.release(bench, ids, "c", force=True)
    assert [d["device"] for d in bench.status()["devices"] if d["lease"]] == [ids[1]]


# Two boards on root ports: nothing says which console is whose.
E1, S1, E2, S2 = "/dev/fake-acm0", "/dev/fake-acm1", "/dev/fake-acm2", "/dev/fake-acm3"


def _host(*paths, esp1="AAAA", esp2="BBBB"):
    ports = {E1: esp_cdc(E1, esp1, "1-2:1.0"), S1: stm_vcp(S1, "STMA", "1-3:1.0"),
             E2: esp_cdc(E2, esp2, "1-4:1.0"), S2: stm_vcp(S2, "STMB", "1-5:1.0")}
    return discover(backends(serial=[ports[p] for p in paths]))


def _claim(bench, devs, path, holder, **kw):
    return lease_ids.claim(bench, lease_ids.ids_for(devs, select(devs, path).id), holder, **kw)


def _release(bench, devs, path, holder, **kw):
    return lease_ids.release(bench, lease_ids.ids_for(devs, select(devs, path).id), holder, **kw)


def _may(bench, devs, path, holder):
    try:
        return lease_ids.check(bench, select(devs, path).lease_ids(), holder, "cdc")["allowed"]
    except HilError as e:
        assert e.code == "BENCH_BUSY"
        return False


def _held(bench):
    return {d["device"]: d["lease"]["holder"] for d in bench.status()["devices"] if d["lease"]}


@pytest.mark.parametrize("paths", [(E1, S1, E2, S2), (E1, S1, E2), (E1, E2)],
                         ids=["both consoles", "one console", "no console"])
@pytest.mark.parametrize("esp2", ["BBBB", "AAAA"], ids=["own serials", "one serial"])
def test_claims_on_two_boards_are_two_leases(bench, paths, esp2) -> None:
    devs = _host(*paths, esp2=esp2)
    one, two = select(devs, E1).id, select(devs, E2).id
    for path, dev_id in ((E1, one), (E2, two)):
        got = _claim(bench, devs, path, "first")
        assert got["granted"] and got["device"] == dev_id
    assert _held(bench) == {one: "first", two: "first"}
    for path in paths:
        assert _may(bench, devs, path, "first")
        assert not _may(bench, devs, path, "second")

    assert _release(bench, devs, E2, "first")["device"] == two
    assert _held(bench) == {one: "first"}
    assert not _may(bench, devs, E1, "second")
    assert _may(bench, devs, E2, "second")
    assert _claim(bench, devs, E2, "second")["granted"]
    assert _may(bench, devs, E1, "first") and not _may(bench, devs, E1, "second")
    assert _may(bench, devs, E2, "second") and not _may(bench, devs, E2, "first")


LISTINGS = [(E1,), (S1,), (E1, S1), (E1, E2), (E1, S1, E2), (E1, S1, S2), (E1, S1, E2, S2)]


@pytest.mark.parametrize("now", LISTINGS)
@pytest.mark.parametrize("then", LISTINGS)
@pytest.mark.parametrize("esp", ["AAAA", "123456"], ids=["mac", "placeholder"])
def test_an_op_is_refused_exactly_when_a_claim_is(tmp_path, then, now, esp) -> None:
    """Whatever was plugged in when the lease was taken, and whatever is now."""
    esp2 = "BBBB" if esp == "AAAA" else esp
    before, after = _host(*then, esp1=esp, esp2=esp2), _host(*now, esp1=esp, esp2=esp2)
    for a in then:
        for b in now:
            bench = Bench(tmp_path / f"{a[-1]}{b[-1]}.json")
            assert _claim(bench, before, a, "first")["granted"]
            allowed = _may(bench, after, b, "second")
            assert allowed == _claim(bench, after, b, "second")["granted"]
            if a == b:
                assert not allowed
                assert _may(bench, after, b, "first")
                assert not _release(bench, after, b, "second")["released"]       # the queue
                assert _release(bench, after, b, "first")["released"]
                assert _held(bench) == {}
                assert _claim(bench, after, b, "second")["granted"]


def test_a_console_that_may_be_either_boards_is_held_with_both(bench) -> None:
    devs = _host(E1, S1, E2)
    _claim(bench, devs, E1, "first")
    assert not _may(bench, devs, S1, None)
    assert not _claim(bench, devs, S1, "second")["granted"]
    with pytest.raises(HilError, match="holds no lease on"):
        _release(bench, devs, E2, "first")
    assert _held(bench) == {select(devs, E1).id: "first"}


def test_a_claim_on_another_board_does_not_shut_the_holder_out(bench) -> None:
    _claim(bench, _host(E1), E1, "first")
    devs = _host(E2, S1)                               # read as one board
    assert _claim(bench, devs, E2, "second")["granted"]
    devs = _host(E1, S1, E2)
    assert _may(bench, devs, E1, "first") and _claim(bench, devs, E1, "first")["granted"]
    assert _may(bench, devs, E2, "second")
    assert not _may(bench, devs, E1, "second") and not _may(bench, devs, E2, "first")


def test_the_check_of_every_id_and_the_claim_are_one_step(bench, monkeypatch) -> None:
    """Another session's claim under another id gets no moment in between."""
    alone, both = _host(E1, S1), _host(E1, S1, E2)
    other = Bench(bench.path, clock=bench.clock)
    steps = []
    txn = Bench._txn

    def counted(self):
        if self is bench:
            steps.append(1)
            if len(steps) == 2:
                _claim(other, alone, E1, "second")
        return txn(self)

    monkeypatch.setattr(Bench, "_txn", counted)
    assert _claim(bench, both, E1, "first")["granted"]
    assert len(steps) == 1
    assert not _claim(other, alone, E1, "second")["granted"]


def test_a_session_waiting_under_another_id_is_next(bench) -> None:
    alone, both = _host(E1, S1), _host(E1, S1, E2)
    _claim(bench, alone, E1, "first")
    waiting = _claim(bench, both, E1, "second")
    assert not waiting["granted"] and waiting["position"] == 1
    _release(bench, both, E1, "first")
    assert not _may(bench, both, E1, "third") and not _claim(bench, both, E1, "third")["granted"]
    assert _claim(bench, both, E1, "second")["granted"]
    assert [q["holder"] for d in bench.status()["devices"] for q in d["queue"]] == ["third"]


def test_a_forced_claim_ends_the_lease_under_another_id(bench) -> None:
    alone, both = _host(E1, S1), _host(E1, S1, E2)
    _claim(bench, alone, E1, "first")
    _claim(bench, alone, E1, "waiting")
    assert _claim(bench, both, E1, "second", force=True)["granted"]
    assert _held(bench) == {select(both, E1).id: "second"}
    assert _may(bench, both, E1, "second") and not _may(bench, both, E1, "first")
    history = [h for d in bench.status()["devices"] for h in d["history"]]
    assert [(h["kind"], h["holder"], h["by"]) for h in history] == [("taken", "first", "second")]
    _release(bench, both, E1, "second")
    assert not _may(bench, both, E1, "third") and _may(bench, both, E1, "waiting")


def test_a_lease_written_without_ids_still_counts(bench) -> None:
    """An older crosspad-hil records only the id it was asked for."""
    alone, both = _host(E1, S1), _host(E1, S1, E2)
    bench.claim(alone[0].id, "first")
    assert not _may(bench, both, E1, "second") and _may(bench, both, E1, "first")
    lease_ids.renew(bench, select(both, S1).lease_ids(), "first")
    assert _release(bench, alone, E1, "first")["released"]


def test_the_card_may_be_paused_after_a_second_board_is_plugged_in(bench) -> None:
    _claim(bench, _host(E1, S1), E1, "first")
    dev = select(_host(E1, S1, E2), E1)
    for device in (dev.id, dev.lease_ids()):
        lease, why_not = pause_permit(bench, device, "first")
        assert lease["holder"] == "first" and why_not is None
        assert "is first's, not second's" in pause_permit(bench, device, "second")[1]
    assert "nobody holds" in pause_permit(bench, "dev_none", "first")[1]


def test_the_status_of_a_board_shows_the_lease_under_its_other_id(bench) -> None:
    _claim(bench, _host(E1, S1), E1, "first")
    dev = select(_host(E1, S1, E2), E1)
    assert bench.status(dev.id)["devices"][0]["lease"]["holder"] == "first"
    old = Bench(bench.path.with_name("old.json"), clock=bench.clock)
    old.claim(_host(E1, S1)[0].id, "first")                      # one id, as main writes it
    old.claim(_host(E1, S1)[0].id, "second")
    assert old.status(dev.lease_ids())["devices"][0]["lease"]["holder"] == "first"
    old.release(_host(E1, S1)[0].id, "first")
    assert old.status(dev.lease_ids())["devices"][0]["reserved_for"]["holder"] == "second"


def _waiting(bench):
    return {d["device"]: [q["holder"] for q in d["queue"]]
            for d in bench.status()["devices"] if d["queue"]}


def test_waiters_under_an_old_id_move_behind_the_next_holder(bench) -> None:
    """Else the board is free and each of two waiters is told to wait for the other."""
    alone, both = _host(E1, S1), _host(E1, S1, E2)
    _claim(bench, alone, E1, "first")
    for holder in ("second", "third"):
        bench.clock.t += 1
        assert not _claim(bench, both, E1, holder)["granted"]
    _release(bench, both, E1, "first")
    assert _claim(bench, both, E1, "second")["granted"]
    bench.clock.t += 1
    assert _claim(bench, both, E1, "fourth")["position"] == 2
    assert _waiting(bench) == {select(both, E1).id: ["third", "fourth"]}
    _release(bench, both, E1, "second")
    assert not _claim(bench, both, E1, "fourth")["granted"]
    assert _claim(bench, both, E1, "third")["granted"]
    assert _waiting(bench) == {select(both, E1).id: ["fourth"]}


def test_a_waiter_written_without_ids_keeps_its_board_when_moved(bench) -> None:
    alone, both = _host(E1, S1), _host(E1, S1, E2)
    bench.claim(alone[0].id, "first")
    _claim(bench, alone, E1, "second")
    bench.claim(alone[0].id, "older")
    data = bench._load()
    for q in data["devices"][alone[0].id]["queue"]:
        if q["holder"] == "older":
            del q["ids"], q["own"]
    bench._save(data)
    _release(bench, alone, E1, "first")
    assert _claim(bench, both, E1, "second")["granted"]
    _release(bench, both, E1, "second")
    assert not _may(bench, alone, E1, "third")
    assert _claim(bench, alone, E1, "older")["granted"]
    assert not _waiting(bench)


@pytest.mark.parametrize("first_in_line", [E1, S1])
def test_two_boards_kept_for_two_waiters_go_to_the_one_who_waited_longer(
        bench, first_in_line) -> None:
    """The ESP port and the console it may own, each with a queue of its own."""
    devs = _host(E1, S1, E2)
    second_in_line = S1 if first_in_line == E1 else E1
    _claim(bench, devs, E1, "holder")
    _claim(bench, devs, S1, "holder")
    _claim(bench, devs, first_in_line, "longer")
    bench.clock.t += 1
    _claim(bench, devs, second_in_line, "shorter")
    _release(bench, devs, E1, "holder")
    _release(bench, devs, S1, "holder")
    assert not _claim(bench, devs, second_in_line, "shorter")["granted"]
    assert _claim(bench, devs, first_in_line, "longer")["granted"]


@pytest.mark.parametrize("used", [E1, E2])
def test_using_one_board_does_not_renew_the_lease_on_the_other(bench, used) -> None:
    devs = _host(E1, S1, E2)
    for path in (E1, E2):
        _claim(bench, devs, path, "first", ttl_s=100.0)
    for _ in range(3):
        bench.clock.t += 90
        assert _may(bench, devs, used, "first")
        lease_ids.touch(bench, select(devs, used).lease_ids(), "first")
    assert _held(bench) == {select(devs, used).id: "first"}


def test_the_daemons_keepalive_renews_the_board_in_use_only(bench) -> None:
    import io

    from crosspad_hil import serve

    listing = backends(serial=[esp_cdc(E1, "AAAA", "1-2:1.0"), stm_vcp(S1, "STMA", "1-3:1.0"),
                               esp_cdc(E2, "BBBB", "1-4:1.0")])
    devs = discover(listing)
    for path in (E1, E2):
        _claim(bench, devs, path, "first", ttl_s=100.0)
    daemon = serve.Daemon(io.StringIO(), io.StringIO(), backends=listing, bench=bench)
    dev = daemon._resolve({"device": E1, "holder": "first"})
    with daemon._bench_hold(dev.id, {"holder": "first"}):
        for _ in range(3):
            bench.clock.t += 90
            daemon._bench_renewed_at = float("-inf")
            daemon._bench_keepalive()
    assert _held(bench) == {dev.id: "first"}


def test_a_forced_claim_on_a_console_ends_the_leases_on_both_boards(bench) -> None:
    devs = _host(E1, S1, E2)
    _claim(bench, devs, E1, "first")
    _claim(bench, devs, E2, "second")
    assert _claim(bench, devs, S1, "third", force=True)["granted"]
    assert _held(bench) == {select(devs, S1).id: "third"}
