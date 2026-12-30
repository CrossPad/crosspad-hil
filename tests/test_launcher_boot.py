"""A board with the launcher installed: its restarts are announced, so they are no boot loop."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from crosspad_hil.knowledge import load
from crosspad_hil.parsers import ConsoleParser
from tests.test_console import make_console  # noqa: F401

MARKERS = load("markers")
BANNER = ["ESP-ROM:esp32s3-20210327", "rst:0x1 (POWERON),boot:0x8 (SPI_FAST_FLASH_BOOT)"]
RESTART = ["ESP-ROM:esp32s3-20210327", "rst:0xc (RTC_SW_CPU_RST),boot:0x8 (SPI_FAST_FLASH_BOOT)"]
CPU0 = "I (312) main_task: Started on CPU0"
FIRMWARE = [CPU0, *[f"I (900) x: {m}" for m in MARKERS["required"]]]
# From the bench, 2026-12-25: a slot at power-up, then the launcher.
SLOT_HANDS_OVER = [CPU0, "I (431) boot_handover: launcher image: ESP_OK, 96 ms"]
LAUNCHER = [
    CPU0,
    "LAUNCHER: boot version=stub-1 from=launcher reset=SW at=371 ms",
    "LAUNCHER: menu countdown slot=A cause=none at=1240 ms",
    "LAUNCHER: countdown 10",
    "LAUNCHER: countdown 1",
    "LAUNCHER: starting slot A (countdown)",
]


def run(lines: list[str]) -> tuple[ConsoleParser, list]:
    p = ConsoleParser(knowledge=MARKERS)
    events = [e for seq, line in enumerate(lines, 1) for e in p.feed(seq, line)]
    return p, events


def test_power_up_through_the_launcher_is_one_boot() -> None:
    p, events = run(BANNER + LAUNCHER + RESTART + FIRMWARE)
    snap = p.snapshot()
    assert snap["boot_complete"] is True
    assert snap["bootloops"] == 0
    assert snap["launcher"] is True
    assert [e.data["announced"] for e in events if e.kind == "reboot"] == [False, True]


def test_slot_launcher_slot_is_one_boot() -> None:
    p, events = run(BANNER + SLOT_HANDS_OVER + RESTART + LAUNCHER + RESTART + FIRMWARE)
    assert p.snapshot()["bootloops"] == 0
    assert [e.data["announced"] for e in events if e.kind == "reboot"] == [False, True, True]


def test_new_launcher_installs_itself() -> None:
    trial = [CPU0, "LAUNCHER: boot version=2 from=ota_1 reset=SW at=370 ms",
             "LAUNCHER: on trial in slot B, installing itself"]
    p, _ = run(BANNER + LAUNCHER + RESTART + trial + RESTART + LAUNCHER + RESTART + FIRMWARE)
    assert p.snapshot()["bootloops"] == 0


def test_a_slot_that_crashes_after_the_launcher_is_a_boot_loop() -> None:
    p, _ = run(BANNER + LAUNCHER + RESTART + [CPU0] + BANNER + [CPU0] + RESTART + FIRMWARE)
    assert p.snapshot()["bootloops"] == 2


def test_a_launcher_that_crashes_is_a_boot_loop() -> None:
    p, _ = run(BANNER + LAUNCHER[:3] + BANNER + LAUNCHER + RESTART + FIRMWARE)
    assert p.snapshot()["bootloops"] == 1


def test_going_round_between_launcher_and_slot_is_a_boot_loop() -> None:
    round_trip = RESTART + SLOT_HANDS_OVER + RESTART + LAUNCHER
    p, _ = run(BANNER + LAUNCHER + round_trip * 3)
    snap = p.snapshot()
    assert snap["boot_complete"] is False
    assert snap["bootloops"] > 0


def test_an_unverified_launcher_announces_nothing() -> None:
    line = "I (431) boot_handover: launcher image: ESP_ERR_IMAGE_INVALID, 96 ms"
    p, _ = run(BANNER + [CPU0, line] + RESTART + FIRMWARE)
    assert p.snapshot()["bootloops"] == 1


def test_a_reset_after_a_boot_is_not_covered_by_an_old_announcement() -> None:
    # The slot said it hands over, could not, and booted; a silent reset later.
    stays = [*SLOT_HANDS_OVER, *FIRMWARE[1:]]
    p, events = run(BANNER + stays + RESTART + FIRMWARE)
    assert p.snapshot()["bootloops"] == 1
    assert [e.data["announced"] for e in events if e.kind == "reboot"] == [False, False]


def test_a_restart_that_did_not_come_covers_no_later_one() -> None:
    for tail in (
        [*LAUNCHER, "LAUNCHER: slot A not started"],
        [*LAUNCHER[:2], "LAUNCHER: on trial in slot B, installing itself", "LAUNCHER: not installed: 3"],
    ):
        p, events = run(BANNER + tail + RESTART + FIRMWARE)
        assert p.snapshot()["bootloops"] == 1, tail[-1]
        assert [e.data["announced"] for e in events if e.kind == "reboot"] == [False, False]


def test_wait_boot_gives_the_launcher_its_countdown(
    make_console: Callable[..., Any],  # noqa: F811
) -> None:
    knowledge = {**MARKERS, "launcher_extra_s": 0.6}
    con, _ = make_console(BANNER + LAUNCHER, knowledge=knowledge)
    boot = con.wait_boot(timeout_s=0.2, settle_s=0.01)
    assert boot.complete is False
    assert 0.8 <= boot.seconds < 5.0
    con.close()

    con, _ = make_console(BANNER, knowledge=knowledge)
    assert con.wait_boot(timeout_s=0.2, settle_s=0.01).seconds < 0.75
