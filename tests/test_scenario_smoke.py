"""Scenario `smoke` against a scripted console (no hardware)."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from crosspad_hil.devices import Device, Ports, SerialPortInfo, UsbMode
from crosspad_hil.errors import NO_CDC_IN_AUDIO_MODE, PORT_BUSY, TIMEOUT, HilError
from crosspad_hil.scenarios import base, get, smoke
from tests.fakes import FakeSerial

CDC_PATH = "/dev/ttyACM0"
CONSOLE_PATH = "/dev/ttyACM1"

# A healthy boot as the STM VCP shows it — the seven REQUIRED_MARKERS of
# hil_smoke.py in the order the firmware prints them, plus one allow-listed
# E-line (a missing STARTUP.wav is cosmetic: ERROR_ALLOWLIST r"file not found").
HEALTHY_BOOT = [
    "ESP-ROM:esp32s3-20210327",
    "I (312) main_task: Started on CPU0",
    "I (900) CrosspadPlatform: Platform fully initialized",
    "I (950) STM32: STM32 ident: r20 fw 1.4",
    "E (1000) SD: file not found: STARTUP.wav",
    "I (1200) main: Crosspad initialization complete",
    "I (1210) main: All systems operational",
    "I (1500) display: LVGL setup done successfully",
    "I (1600) gui: App registry initialized",
    "I (1700) gui: LoadMainScreen completed successfully",
]


class BootingSerial(FakeSerial):
    """STM VCP stand-in: the esptool pulse (RTS high then low) makes the ESP boot.

    Lines are delivered 0.3 s after RTS falls, i.e. after Console.reset() has
    finished `reset_pulse()` (0.1 s) and `parser.reset_boot_tracking()`, so the
    boot is counted in the fresh boot window exactly as on hardware.
    """

    def __init__(self, boot_lines: list[str]) -> None:
        super().__init__(timeout=0.01)
        self.boot_lines = list(boot_lines)
        self.boots = 0

    @property
    def rts(self) -> bool:
        return FakeSerial.rts.fget(self)  # type: ignore[attr-defined]

    @rts.setter
    def rts(self, value: bool) -> None:
        was = FakeSerial.rts.fget(self)  # type: ignore[attr-defined]
        FakeSerial.rts.fset(self, value)  # type: ignore[attr-defined]
        if was and not value:
            self.boots += 1
            threading.Timer(0.3, self.feed, [list(self.boot_lines)]).start()


def make_device() -> Device:
    return Device(
        id="dev_ab12",
        serial="CP-1",
        usb_mode=UsbMode.DEFAULT,
        ports=Ports(
            cdc=SerialPortInfo(path=CDC_PATH, vid=0x303A, pid=0x3456,
                               serial="CP-1", product="Crosspad", location="1-2.1"),
            console=SerialPortInfo(path=CONSOLE_PATH, vid=0x0483, pid=0x5740,
                                   serial="STM-1", product="CrossPad MIDI+Serial",
                                   location="1-2.2"),
        ),
    )


# What a healthy board answers after that boot: the launcher's apps (the link's
# readiness probe) and every linker wrap called at least once.
HEALTHY_WRAPS = ("WRAP: dcd_event_handler=212 lv_malloc_core=48213 lv_realloc_core=977 "
                 "lv_free_core=41002 sdmmc_card_init=1 sdmmc_read_sectors=1630 "
                 "sdmmc_write_sectors=6")
APPS = ("APP_LIST", "APPS: Sampler,Mixer running=-")
# The same boot with a card in: the card's wraps are asserted only then.
HEALTHY_BOOT_SD = [*HEALTHY_BOOT, "I (1800) SD: SD Card mounted successfully"]
# The same board's reset log: no core dump, or an old boot's.
RESETS = ("RESET_LOG", ["RSTLOG: n=2 coredump_seq=0",
                        " #41 POWERON stm_last=0x01 stm_total=41 stm_wd=0 prev=3m app=Sampler",
                        " #40 POWERON stm_last=0x01 stm_total=40 stm_wd=0 prev=1m app=Sampler"])
FW_SLOTS = ("FW_SLOTS", ["FWSLOT: slot=A running=0 state=confirmed pkg=- ver=1.2.1 kit=full",
                         "FWSLOT: slot=B running=1 state=confirmed pkg=- ver=1.2.2 kit=full",
                         "FWSLOT: rollback=1"])
WIFI = ("WIFI_STATUS",
        "WIFI: state=off ssid=\"\" rssi=0 ip=0.0.0.0 leases=0 fail=none reason=0 enabled=1")
MEM = ("MEM", "MEM: int_free=86247 int_largest=23540 int_min=46727 "
              "psram_free=2711376 psram_largest=2555892")


class Board(FakeSerial):
    """A board that knows WRAP_STATS knows these too; what the script says about them counts."""

    def __init__(self, script: Any, **kw: Any) -> None:
        told = {cmd for cmd, _reply in script}
        super().__init__([*script, *(v for v in (FW_SLOTS, WIFI, MEM, RESETS) if v[0] not in told)], **kw)


MKDIR = ("FS_MKDIR /sdcard/.hil_wrap_probe", "OK")
RMDIR = ("FS_DELETE /sdcard/.hil_wrap_probe", "OK")


def make_ctx(tmp_path: Path, lines: list[str],
             cdc: FakeSerial | None = None) -> tuple[base.Context, BootingSerial]:
    fake = BootingSerial(lines)
    cdc_fake = cdc if cdc is not None else Board([APPS, ("WRAP_STATS", HEALTHY_WRAPS)],
                                                      timeout=0.01)
    opened: list[str] = []

    def factory(path: str, **kw: Any) -> FakeSerial:
        opened.append(path)
        assert path in (CONSOLE_PATH, CDC_PATH), path
        return fake if path == CONSOLE_PATH else cdc_fake

    ctx = base.Context(device=make_device(), workdir=tmp_path,
                       cancelled=threading.Event(), log=lambda s: None,
                       serial_factory=factory)
    ctx.opened_paths = opened  # type: ignore[attr-defined]
    return ctx, fake


@pytest.fixture(autouse=True)
def fast_settle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(smoke, "SETTLE_S", 0.2)
    monkeypatch.setattr(smoke, "RESTART_S", 0.0)


@pytest.fixture(autouse=True)
def lock_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))


def test_registered() -> None:
    assert get("smoke") is smoke.SCENARIO
    assert smoke.SCENARIO.name == "smoke"
    assert smoke.Params().timeout == 25
    assert smoke.Params().flash is None


def test_healthy_boot_passes(tmp_path: Path) -> None:
    ctx, fake = make_ctx(tmp_path, HEALTHY_BOOT)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is True
    assert report.exit_code == 0
    assert report.data["pass"] is True
    assert report.data["missing"] == []
    assert report.data["errors"] == []          # "file not found" is allow-listed
    assert report.data["fatal"] == []
    assert report.data["bootloops"] == 0
    assert "SD Card mounted successfully" in report.data["optional_missing"]
    assert {"pass", "missing", "optional_missing", "errors", "fatal", "bootloops",
            "seconds", "port"} <= set(report.data)
    assert report.data["port"] == CONSOLE_PATH
    assert [a.role for a in report.artifacts] == ["console"]
    assert report.artifacts[0].path == str(tmp_path / "console.log")
    assert (tmp_path / "console.log").read_text(encoding="utf-8").count("\n") >= 10
    assert "HIL SMOKE: PASS" in report.summary
    # The device was reset once, esptool-style, and RTS was released afterwards.
    assert fake.boots == 1
    rts = [v for attr, v in fake.control_history if attr == "rts"]
    assert True in rts and rts[-1] is False
    assert all(v is False for attr, v in fake.control_history if attr == "dtr")


def test_missing_marker_fails(tmp_path: Path) -> None:
    lines = [ln for ln in HEALTHY_BOOT if "STM32 ident:" not in ln]
    ctx, _fake = make_ctx(tmp_path, lines)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=2), base.Progress())
    assert report.passed is False
    # A boot that failed is the finding: the board is not asked about its wraps.
    assert "wraps" not in report.data and "wifi_ram" not in report.data
    assert ctx.opened_paths == [CONSOLE_PATH]  # type: ignore[attr-defined]
    assert report.exit_code == 1
    assert report.data["pass"] is False
    assert report.data["missing"] == ["STM32 ident:"]
    assert "MISSING MARKER: STM32 ident:" in report.summary
    assert "HIL SMOKE: FAIL" in report.summary


def test_fatal_fails(tmp_path: Path) -> None:
    lines = list(HEALTHY_BOOT[:4])
    lines.append("Guru Meditation Error: Core  0 panic'ed (LoadProhibited).")
    ctx, _fake = make_ctx(tmp_path, lines)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=2), base.Progress())
    assert report.passed is False
    assert report.exit_code == 1
    assert report.data["fatal"] == ["Guru Meditation Error: Core  0 panic'ed (LoadProhibited)."]
    assert "FATAL: Guru Meditation" in report.summary
    assert len(report.data["missing"]) == 5      # everything after the panic is gone


def test_unallowed_error_line_fails(tmp_path: Path) -> None:
    lines = list(HEALTHY_BOOT)
    lines.insert(5, "E (1100) i2c: timeout waiting for ack")
    ctx, _fake = make_ctx(tmp_path, lines)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is False
    assert report.exit_code == 1
    assert report.data["errors"] == ["E (1100) i2c: timeout waiting for ack"]
    assert "ERROR LINE: E (1100) i2c: timeout waiting for ack" in report.summary


def test_boot_loop_fails(tmp_path: Path) -> None:
    # hil_smoke.evaluate: boots = max(count per BOOT_MARKER); bootloops = boots - 1
    lines = list(HEALTHY_BOOT[:2]) + list(HEALTHY_BOOT)
    ctx, _fake = make_ctx(tmp_path, lines)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is False
    assert report.data["bootloops"] == 1
    assert "BOOT LOOP: device reset 1 extra time(s)" in report.summary


def test_no_banner_is_env_error(tmp_path: Path) -> None:
    ctx, _fake = make_ctx(tmp_path, [])
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=1), base.Progress())
    assert report.passed is False
    assert report.exit_code == 2
    assert report.data["pass"] is False
    assert "No boot banner" in report.summary


def test_no_flash_when_param_is_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(smoke, "flash", lambda *a, **k: calls.append((a, k)))
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT)
    smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert calls == []


def test_flash_called_with_firmware(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, Path, bool | None]] = []

    def fake_flash(device: Device, firmware: Path, **kw: Any) -> dict[str, Any]:
        calls.append((device.id, Path(firmware), kw.get("wait_boot")))
        return {"flash": {"bytes": 1, "seconds": 0.1, "kbps": 1.0,
                          "version": "x", "mode": "full"}, "boot": None}

    monkeypatch.setattr(smoke, "flash", fake_flash)
    monkeypatch.setattr(smoke, "POST_FLASH_S", 0.0)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT)
    report = smoke.SCENARIO.run(
        ctx, smoke.Params(flash="build/CrossPad.bin", timeout=5), base.Progress())
    assert calls == [("dev_ab12", Path("build/CrossPad.bin"), False)]
    assert report.passed is True
    assert report.data["flash"]["mode"] == "full"


def test_flash_failure_is_env_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from crosspad_hil.errors import FLASH_FAILED, HilError

    def failing_flash(device: Device, firmware: Path, **kw: Any) -> dict[str, Any]:
        raise HilError(FLASH_FAILED, "OTA_ERROR 3", hint="re-run")

    monkeypatch.setattr(smoke, "flash", failing_flash)
    ctx, fake = make_ctx(tmp_path, HEALTHY_BOOT)
    report = smoke.SCENARIO.run(
        ctx, smoke.Params(flash="build/CrossPad.bin", timeout=5), base.Progress())
    assert report.passed is False
    assert report.exit_code == 2
    assert report.summary == "FLASH FAILED: OTA_ERROR 3"
    assert report.data["flash_error"]["code"] == FLASH_FAILED
    assert fake.boots == 0                        # never got as far as the console


# ── linker wraps (WRAP_STATS) ────────────────────────────────────────────


def wraps_line(**override: int) -> str:
    calls = {"dcd_event_handler": 212, "lv_malloc_core": 48213, "lv_realloc_core": 977,
             "lv_free_core": 41002, "sdmmc_card_init": 1, "sdmmc_read_sectors": 1630,
             "sdmmc_write_sectors": 6}
    calls.update(override)
    return "WRAP: " + " ".join(f"{k}={v}" for k, v in calls.items())


def test_healthy_boot_reports_every_wrap_called(tmp_path: Path) -> None:
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is True
    wraps = report.data["wraps"]
    assert wraps["supported"] is True
    assert wraps["zero"] == []
    assert wraps["calls"]["sdmmc_read_sectors"] == 1630
    assert len(wraps["calls"]) == 7
    assert ctx.opened_paths == [CONSOLE_PATH, CDC_PATH, CDC_PATH, CDC_PATH]  # type: ignore[attr-defined]


@pytest.mark.parametrize("name", ["dcd_event_handler", "lv_malloc_core", "lv_realloc_core",
                                  "lv_free_core", "sdmmc_card_init", "sdmmc_read_sectors",
                                  "sdmmc_write_sectors"])
def test_a_wrap_never_called_fails(tmp_path: Path, name: str) -> None:
    if name in smoke.WRAPS_NOT_CHECKED:
        pytest.skip(f"{name} is not asserted: {smoke.WRAPS_NOT_CHECKED[name]}")
    cdc = Board([APPS, MKDIR, RMDIR, ("WRAP_STATS", wraps_line(**{name: 0}))],
                     timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is False
    assert report.exit_code == 1
    assert report.data["wraps"]["zero"] == [name]
    assert f"WRAP NEVER CALLED: {name}" in report.summary
    assert "HIL SMOKE: FAIL" in report.summary


PUT = ("FS_PUT 2 46ea081f /sdcard/.hil_wrap_file", "FS_READY")
RMFILE = ("FS_DELETE /sdcard/.hil_wrap_file", "OK")
NO_FILES = " f_open=0 f_close=0 f_rename=0 f_unlink=0"
SOME_FILES = " f_open=1 f_close=1 f_rename=1 f_unlink=1"


def test_a_boot_that_opened_no_file_is_asked_to_make_one(tmp_path: Path) -> None:
    """A kit of one app boots without opening a file; its wraps are fine."""
    cdc = Board([APPS, ("WRAP_STATS", wraps_line() + NO_FILES), PUT, ("x", "FS_OK 46ea081f"),
                      RMFILE, ("WRAP_STATS", wraps_line() + SOME_FILES)], timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is True
    assert report.data["wraps"]["calls"]["f_open"] == 1


def test_a_file_wrap_the_probe_does_not_move_fails(tmp_path: Path) -> None:
    cdc = Board([APPS, ("WRAP_STATS", wraps_line() + NO_FILES), PUT, ("x", "FS_OK 46ea081f"),
                      RMFILE, ("WRAP_STATS", wraps_line() + " f_open=0 f_close=1")], timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is False
    assert report.data["wraps"]["zero"] == ["f_open"]


def test_a_wrap_the_scenario_does_not_know_is_asserted_too(tmp_path: Path) -> None:
    line = wraps_line() + " ff_mutex_take=0"
    cdc = Board([APPS, ("WRAP_STATS", line)], timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is False
    assert report.data["wraps"]["zero"] == ["ff_mutex_take"]


def test_a_wrap_named_as_not_checked_is_reported_not_asserted(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(smoke, "WRAPS_NOT_CHECKED",
                        {"sdmmc_write_sectors": "a boot only reads the card"})
    cdc = Board([APPS, ("WRAP_STATS", wraps_line(sdmmc_write_sectors=0))], timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is True
    assert report.data["wraps"]["zero"] == []
    assert report.data["wraps"]["not_checked"] == {
        "sdmmc_write_sectors": "a boot only reads the card"}
    assert ("note: wrap not checked: sdmmc_write_sectors=0 (a boot only reads the card)"
            in report.summary)


def test_reply_with_no_counts_fails(tmp_path: Path) -> None:
    cdc = Board([APPS, ("WRAP_STATS", "WRAP:")], timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is False
    assert "WRAP_STATS FAILED: the reply lists no wrap" in report.summary


def test_firmware_without_the_verb_passes_with_a_note(tmp_path: Path) -> None:
    cdc = FakeSerial([APPS], timeout=0.01)          # WRAP_STATS is echoed back
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is True
    assert report.exit_code == 0
    assert report.data["wraps"]["supported"] is False
    assert "note: linker wraps not checked: this firmware has no WRAP_STATS" in report.summary


class GluedEchoSerial(FakeSerial):
    """Firmware up to v1.1.1: the echo of an unknown verb has no line end."""

    def write(self, data: bytes) -> int:
        if data.strip() == b"WRAP_STATS":
            self.written.append("WRAP_STATS")
            self._rx.append(b"WRAP_STATS")
            return len(data)
        return super().write(data)


def test_firmware_whose_echo_has_no_line_end_passes_with_a_note(tmp_path: Path) -> None:
    cdc = GluedEchoSerial([APPS, ("CDC_STATS", "CDCSTATS: rx=10 cmds=2 drop=0")], timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is True
    assert report.data["wraps"]["supported"] is False
    # The probe pushed the echo out, so the next scenario's first reply is whole.
    assert cdc.written[-2:] == ["WRAP_STATS", "CDC_STATS"]


def test_without_both_checks_smoke_leaves_the_cdc_port_alone(tmp_path: Path) -> None:
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5, wraps=False, wifi_ram=False), base.Progress())
    assert report.passed is True
    assert "wraps" not in report.data and "wifi_ram" not in report.data
    assert ctx.opened_paths == [CONSOLE_PATH]  # type: ignore[attr-defined]


def test_board_that_cannot_be_asked_fails(tmp_path: Path) -> None:
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD)

    def refuse() -> Any:
        raise HilError(TIMEOUT, "no APPS: reply within 25s")

    ctx.open_cdc = refuse  # type: ignore[method-assign]
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is False
    assert report.exit_code == 1
    assert "WRAP_STATS FAILED: TIMEOUT: no APPS: reply within 25s" in report.summary


def test_busy_port_is_an_environment_error(tmp_path: Path) -> None:
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD)

    def refuse() -> Any:
        raise HilError(PORT_BUSY, "/dev/ttyACM0 is held by pid 1")

    ctx.open_cdc = refuse  # type: ignore[method-assign]
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is False
    assert report.exit_code == 2


def test_audio_profile_has_no_cdc_and_says_so(tmp_path: Path) -> None:
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD)

    def refuse() -> Any:
        raise HilError(NO_CDC_IN_AUDIO_MODE, "dev_ab12 is in MIDI+UAC2 profile")

    ctx.open_cdc = refuse  # type: ignore[method-assign]
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is True
    assert ("note: linker wraps not checked: no CDC endpoint in the MIDI+UAC2 profile"
            in report.summary)


def test_without_a_card_the_card_wraps_are_reported_not_asserted(tmp_path: Path) -> None:
    line = wraps_line(sdmmc_card_init=1, sdmmc_read_sectors=0, sdmmc_write_sectors=0)
    cdc = Board([APPS, ("WRAP_STATS", line)], timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT, cdc)       # no mount line in this boot
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is True
    assert report.data["wraps"]["zero"] == []
    assert set(report.data["wraps"]["not_checked"]) == set(smoke.SD_WRAPS) - set(smoke.FILE_WRAPS)
    assert ("note: wrap not checked: sdmmc_read_sectors=0 (no card mounted in this boot)"
            in report.summary)
    assert not any(w.startswith("FS_") for w in cdc.written)


def test_without_a_card_the_other_wraps_are_still_asserted(tmp_path: Path) -> None:
    cdc = Board([APPS, ("WRAP_STATS", wraps_line(lv_malloc_core=0))], timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is False
    assert report.data["wraps"]["zero"] == ["lv_malloc_core"]


def test_a_boot_that_wrote_nothing_gets_a_card_write_first(tmp_path: Path) -> None:
    cdc = Board([APPS, MKDIR, RMDIR,
                      ("WRAP_STATS", wraps_line(sdmmc_write_sectors=0)),
                      ("WRAP_STATS", wraps_line(sdmmc_write_sectors=10))], timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is True
    assert report.data["wraps"]["calls"]["sdmmc_write_sectors"] == 10
    first = cdc.written.index("WRAP_STATS")
    assert cdc.written[first:first + 4] == ["WRAP_STATS", MKDIR[0], RMDIR[0], "WRAP_STATS"]


def test_write_wrap_still_at_zero_after_a_card_write_fails(tmp_path: Path) -> None:
    cdc = Board([APPS, MKDIR, RMDIR,
                      ("WRAP_STATS", wraps_line(sdmmc_write_sectors=0))], timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is False
    assert report.data["wraps"]["zero"] == ["sdmmc_write_sectors"]
    assert "WRAP NEVER CALLED: sdmmc_write_sectors" in report.summary


def test_a_directory_left_by_a_dead_run_is_still_a_write(tmp_path: Path) -> None:
    cdc = Board([APPS, (MKDIR[0], "FS_ERR mkdir_17"), RMDIR,
                      ("WRAP_STATS", wraps_line(sdmmc_write_sectors=0)),
                      ("WRAP_STATS", wraps_line(sdmmc_write_sectors=4))], timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is True
    assert report.data["wraps"]["not_checked"] == {}


def test_card_that_refuses_the_write_leaves_the_write_wrap_unchecked(tmp_path: Path) -> None:
    cdc = Board([APPS, (MKDIR[0], "FS_ERR mkdir_30"), (RMDIR[0], "FS_ERR stat_2"),
                      ("WRAP_STATS", wraps_line(sdmmc_write_sectors=0))], timeout=0.01)
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is True
    assert list(report.data["wraps"]["not_checked"]) == ["sdmmc_write_sectors"]
    assert "the card write that runs it failed" in report.summary


# ── internal RAM for the WiFi radio ──────────────────────────────────────


def wifi_cdc(status: str, int_free: int, kit: str = "full") -> FakeSerial:
    return Board([
        APPS, ("WRAP_STATS", HEALTHY_WRAPS),
        ("FW_SLOTS", ["FWSLOT: slot=A running=0 state=confirmed pkg=- ver=1.2.1 kit=full",
                      f"FWSLOT: slot=B running=1 state=confirmed pkg=- ver=1.2.2 kit={kit}",
                      "FWSLOT: rollback=1"]),
        ("WIFI_STATUS", f'WIFI: {status} enabled=1'),
        ("MEM", f"MEM: int_free={int_free} int_largest=23540 int_min=46727 "
                "psram_free=2711376 psram_largest=2555892")], timeout=0.01)


OFF = 'state=off ssid="" rssi=0 ip=0.0.0.0 leases=0 fail=none reason=0'


@pytest.mark.parametrize(("status", "int_free", "passes", "says"), [
    # v1.2.1's image (dev_fd00, 2026-12-22): refused, and the board fine otherwise.
    ('state=failed ssid="" rssi=0 ip=0.0.0.0 leases=0 fail=no_mem reason=0 int_init=60699',
     60699, False, "WIFI DOES NOT START: no_mem"),
    # The same image with no network saved: nothing asked for the radio.
    (OFF, 60699, False, "TOO LITTLE RAM FOR WIFI"),
    # It starts, but the next few kB of statics would end that.
    ('state=up ssid="x" rssi=-20 ip=10.0.0.2 leases=1 fail=none reason=0 int_init=68303',
     33395, False, "TOO LITTLE RAM FOR WIFI"),
    # The radio is on and holds its memory: what was free at its start counts.
    ('state=up ssid="x" rssi=-20 ip=10.0.0.2 leases=1 fail=none reason=0 int_init=80859',
     45955, True, "wifi ram: 80859 B"),
    (OFF, 86247, True, "wifi ram: 86247 B"),
    # A failure that is not memory is not this check's.
    ('state=failed ssid="x" rssi=0 ip=0.0.0.0 leases=0 fail=auth reason=15 int_init=80859',
     80000, True, "wifi ram: 80859 B"),
])
def test_ram_for_wifi(tmp_path: Path, status: str, int_free: int, passes: bool,
                      says: str) -> None:
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, wifi_cdc(status, int_free))
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is passes, report.summary
    assert report.exit_code == (0 if passes else 1)
    assert says in report.summary


def test_a_kit_of_one_app_is_not_asked_for_wifi_ram(tmp_path: Path) -> None:
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, wifi_cdc(OFF, 5000, kit="doom"))
    report = smoke.SCENARIO.run(ctx, smoke.Params(timeout=5), base.Progress())
    assert report.passed is True
    assert "not checked: the running firmware is the doom kit" in report.summary


# ── a crash after the boot the console captured ──────────────────────────


# CP0051, 2026-12-30: up, and ten seconds later down in LVGL's FPS counter.
CRASHED = ("RESET_LOG", ["RSTLOG: n=255 coredump_seq=835",
                         " #835 PANIC stm_last=0x01 stm_total=972 stm_wd=9 prev=0m app=Sampler COREDUMP",
                         " #834 POWERON stm_last=0x01 stm_total=971 stm_wd=9 prev=0m app=Sampler"])
DUMP = ("COREDUMP_INFO", ["COREDUMP: seq=835 task=taskLVGL pc=0x4218294b cause=6 vaddr=0x00000000 depth=5",
                          " bt: 0x4218294b 0x42181ddc 0x42181ebc"])


def run_with(tmp_path: Path, cdc: FakeSerial, **params: Any) -> base.Report:
    ctx, _fake = make_ctx(tmp_path, HEALTHY_BOOT_SD, cdc)
    return smoke.SCENARIO.run(ctx, smoke.Params(timeout=5, **params), base.Progress())


def test_a_crash_after_the_boot_fails(tmp_path: Path) -> None:
    report = run_with(tmp_path, Board([APPS, ("WRAP_STATS", HEALTHY_WRAPS), CRASHED, DUMP], timeout=0.01))
    assert report.passed is False
    assert report.exit_code == 1
    assert "CRASHED AFTER THE BOOT: COREDUMP: seq=835 task=taskLVGL" in report.summary
    assert "bt: 0x4218294b" in report.summary


def test_a_crash_is_named_when_it_broke_another_check(tmp_path: Path) -> None:
    # The verbs after the crash go unanswered; that is not an old firmware.
    report = run_with(tmp_path, FakeSerial([APPS, ("WRAP_STATS", HEALTHY_WRAPS), CRASHED, DUMP],
                                           timeout=0.01))
    assert report.passed is False
    assert "WIFI RAM FAILED" in report.summary
    assert "CRASHED AFTER THE BOOT" in report.summary


def test_the_core_dump_of_an_older_boot_is_not_this_ones(tmp_path: Path) -> None:
    old = ("RESET_LOG", ["RSTLOG: n=255 coredump_seq=835",
                         " #841 POWERON stm_last=0x01 stm_total=978 stm_wd=9 prev=0m app=Sampler"])
    report = run_with(tmp_path, Board([APPS, ("WRAP_STATS", HEALTHY_WRAPS), old, DUMP], timeout=0.01))
    assert report.passed is True, report.summary
    assert report.data["crash"] == {"crashed": False, "boot": 841, "coredump_boot": 835}


def test_the_reset_log_is_asked_again_while_the_board_restarts(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(smoke, "RESTART_POLL_S", 0.01)
    monkeypatch.setattr(smoke, "RESTART_S", 5.0)
    asked = []

    def read(link: Any) -> dict[str, Any]:
        asked.append(1)
        if len(asked) < 3:
            raise HilError(TIMEOUT, "no RSTLOG: reply")
        return {"crashed": False, "boot": 5, "coredump_boot": 0}

    monkeypatch.setattr(smoke, "read_crash", read)
    report = run_with(tmp_path, Board([APPS, ("WRAP_STATS", HEALTHY_WRAPS)],
                                           timeout=0.01))
    assert report.passed is True, report.summary
    assert len(asked) == 3


def test_a_board_that_does_not_come_back_fails(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(smoke, "RESTART_POLL_S", 0.01)
    monkeypatch.setattr(smoke, "RESTART_S", 0.05)

    def silent(link: Any) -> dict[str, Any]:
        raise HilError(TIMEOUT, "no RSTLOG: reply")

    monkeypatch.setattr(smoke, "read_crash", silent)
    report = run_with(tmp_path, Board([APPS, ("WRAP_STATS", HEALTHY_WRAPS)],
                                           timeout=0.01))
    assert report.passed is False
    assert "RESET_LOG FAILED: TIMEOUT: no RSTLOG: reply" in report.summary


def test_wifi_verbs_unknown_without_the_wraps_check_are_an_old_firmware(tmp_path: Path) -> None:
    report = run_with(tmp_path, FakeSerial([APPS, RESETS], timeout=0.01), wraps=False)
    assert report.passed is True, report.summary
    assert "this firmware has no FW_SLOTS or WIFI_STATUS" in report.summary
