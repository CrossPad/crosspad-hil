"""sampler_record scoring: one lost onset passes; a lost step or a lost pad does not."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from crosspad_hil.scenarios import sampler_record as sr


def _score(monkeypatch, missed, *, rates=(2, 4, 8), pads=16):
    """What the scoring makes of a take in which the hits `missed` picks never sounded."""
    pattern, steps, _ = sr.build_schedule(list(map(float, rates)), step_s=3.0, gap_s=1.0,
                                          pads=list(range(pads)), gate_ms=30, velocity=110)
    lost = [i for i, hit in enumerate(pattern) if i and missed(i, hit["pad"], steps)]
    monkeypatch.setattr(sr, "analyze_wav", lambda *a, **k: {"missed": lost})
    monkeypatch.setattr(sr, "onset_windows", lambda rates: {})
    data = {"failures": [], "failed_rates": [], "audible": 0, "onset": None,
            "steps": [{"rate": s["rate"], "audible": 0, "ratio": 0.0} for s in steps]}
    ctx = SimpleNamespace(log=lambda *_: None)
    schedule = [hit["t_ms"] / 1000 for hit in pattern]
    sr.SamplerRecordScenario()._score(ctx, sr.Params(), None, data, steps, schedule)
    return data


def test_one_missed_onset_in_a_six_hit_step_passes(monkeypatch) -> None:
    data = _score(monkeypatch, lambda i, pad, steps: i == steps[0]["indices"][2])
    assert data["steps"][0]["ratio"] == pytest.approx(0.833)
    assert not data["failed_rates"] and not data["failures"]


def test_hits_going_missing_across_the_take_still_fail(monkeypatch) -> None:
    data = _score(monkeypatch, lambda i, pad, steps: i % 5 == 0)
    assert data["failed_rates"]


def test_a_small_step_that_is_mostly_lost_fails_when_it_is_the_only_one(monkeypatch) -> None:
    data = _score(monkeypatch, lambda i, pad, steps: i == steps[0]["indices"][0], rates=(2,))
    assert data["failed_rates"] == [2.0]


@pytest.mark.parametrize("silent", [3, 15])
def test_a_silent_pad_fails(monkeypatch, silent) -> None:
    data = _score(monkeypatch, lambda i, pad, steps: pad == silent, rates=(2, 4, 8, 12, 16))
    assert f"pad(s) never audible: {silent}" in data["failures"]


DEFAULT_RATES = sr.Params().rates


def _fails(data) -> bool:
    return bool(data["failed_rates"] or data["failures"])


@pytest.mark.parametrize("lost", [2, 3, 5, 6])
def test_a_small_step_that_loses_more_than_one_hit_fails(monkeypatch, lost) -> None:
    data = _score(monkeypatch, lambda i, pad, steps: i in steps[0]["indices"][:lost],
                  rates=DEFAULT_RATES)
    assert data["failed_rates"] == [2.0]


def test_a_healthy_take_may_lose_any_one_hit(monkeypatch) -> None:
    total = sum(round(3 * r) for r in DEFAULT_RATES)
    for lost in range(1, total + 1):
        assert not _fails(_score(monkeypatch, lambda i, pad, steps, lost=lost: i == lost,
                                 rates=DEFAULT_RATES)), lost


def test_two_lost_hits_of_one_pad_in_different_steps_pass(monkeypatch) -> None:
    def lost(i, pad, steps):
        return any(i == next(j for j, q in zip(s["indices"], s["pads"], strict=True) if q == 7)
                   for s in steps[3:5])
    assert not _fails(_score(monkeypatch, lost, rates=DEFAULT_RATES))


@pytest.mark.parametrize("heard", [1, 2], ids=["heard once", "every 2nd hit"])
@pytest.mark.parametrize("pads", [8, 16])
def test_a_pad_that_mostly_does_not_sound_fails(monkeypatch, pads, heard) -> None:
    seen = []

    def lost(i, pad, steps):
        if pad != 1:
            return False
        seen.append(i)
        return len(seen) % 2 == 0 if heard == 2 else len(seen) != 3
    data = _score(monkeypatch, lost, rates=DEFAULT_RATES, pads=pads)
    assert any(f.startswith("pad(s) losing hits: 1 (") for f in data["failures"])


def test_a_pad_hit_once_and_not_heard_fails(monkeypatch) -> None:
    data = _score(monkeypatch, lambda i, pad, steps: pad == 3, rates=(2, 4))
    assert data["failures"] == ["pad(s) never audible: 3"]


def test_a_pad_heard_in_a_faster_step_is_not_silent(monkeypatch) -> None:
    data = _score(monkeypatch, lambda i, pad, steps: pad == 3 and i in steps[0]["indices"],
                  rates=(2, 4, 20))
    assert not _fails(data)
