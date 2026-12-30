"""sampler_record scoring: small steps are pooled, a silent pad still fails."""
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
