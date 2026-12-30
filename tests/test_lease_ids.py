"""Two honest sessions never both own one board; one board alone is as before."""
from __future__ import annotations

import pytest

from crosspad_hil import lease_ids
from crosspad_hil.bench import Bench
from crosspad_hil.devices import discover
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
