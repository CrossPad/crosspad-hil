"""Boot smoke test — port of platform-idf/tools/hil_smoke.py.

Resets the device through the STM32 VCP bridge (esptool-style DTR/RTS pulse —
the bridge turns it into EN/IO0), captures the boot log and asserts:

  * every required marker appears (knowledge/markers.yaml `required`),
  * no E-level line outside the allow-list (`error_allow`),
  * no Guru Meditation / abort / assert / boot loop (`fatal_patterns`),
  * every function the firmware replaces at link time was called (CDC
    `WRAP_STATS` after the boot; the card's write wrap after one directory
    made and removed on the card, its file wraps after one file; see
    WRAPS_NOT_CHECKED below),
  * the full kit has the internal RAM its WiFi radio needs to start (CDC
    `WIFI_STATUS` and `MEM`; see WIFI_START_BYTES below),
  * the board did not crash after the boot the console captured (CDC
    `RESET_LOG`): the verbs that fall into the restart go unanswered, and the
    core dump says why.

Exit code 0 = PASS, 1 = FAIL, 2 = no boot banner at all / flash failed.
"""
from __future__ import annotations

import re
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from crosspad_hil import verbs
from crosspad_hil.console import BootResult
from crosspad_hil.errors import (
    NO_CDC_IN_AUDIO_MODE,
    NOT_SUPPORTED,
    PORT_BUSY,
    TIMEOUT,
    UNKNOWN_VERB,
    HilError,
)
from crosspad_hil.knowledge import load as load_knowledge
from crosspad_hil.ota import flash
from crosspad_hil.scenarios import register
from crosspad_hil.scenarios.base import ENV_EXIT_CODES, Artifact, Context, Progress, Report

# from hil_smoke.capture_boot: after the last required marker keep reading for
# 3 s so a late error is still caught.
SETTLE_S: float = 3.0
# from hil_smoke.main: time.sleep(3)  # let the device reboot and re-enumerate
POST_FLASH_S: float = 3.0

# The firmware replaces functions of IDF, TinyUSB and LVGL at link time
# (-Wl,--wrap in platform-idf main/CMakeLists.txt): the card's sector layer,
# LVGL's allocator, TinyUSB's event handler. When a library update renames or
# inlines one, or moves its caller, the firmware still links and boots and the
# replacement is simply never called. WRAP_STATS counts each wrap's calls since
# boot, and a boot with a card in, a screen drawn and a host on USB runs every
# one of them but the card write (WRITE_PROBE_DIR, below).
#
# Wraps smoke reads and reports but does not assert, each with why. None today:
# a wrap the firmware lists and this does not name is asserted.
WRAPS_NOT_CHECKED: dict[str, str] = {}
# The card's wraps run only with a card in: without the boot's mount line they
# are reported, not asserted.
SD_WRAPS: tuple[str, ...] = ("sdmmc_card_init", "sdmmc_read_sectors", "sdmmc_write_sectors",
                             "f_open", "f_close", "f_rename", "f_unlink")
# FAT's own calls. A kit of one app may boot without opening a file.
FILE_WRAPS: tuple[str, ...] = ("f_open", "f_close", "f_rename", "f_unlink")
SD_MOUNT_MARKER = "SD Card mounted successfully"
NO_CARD = "no card mounted in this boot"
# A boot only reads the card (measured: sdmmc_write_sectors=0 after it), so
# smoke makes one directory there and removes it: six sector writes and four.
WRITE_WRAP = "sdmmc_write_sectors"
WRITE_PROBE_DIR = "/sdcard/.hil_wrap_probe"
FILE_PROBE = "/sdcard/.hil_wrap_file"
FILE_PROBE_LINE = "x"
# The echo of a verb the firmware does not have, on releases up to v1.1.1: sent
# without a line end, so it arrives glued to the front of the next reply.
ECHO_PROBE_VERB = "CDC_STATS"

# What the first WiFi start asks of internal RAM (platform-idf main/wifi_link.cpp:
# kWifiMinInternalTotal + kControlTaskBytes + kNetStackBytes). Under it every
# start is refused with no_mem and the board looks fine otherwise: v1.2.0 and
# v1.2.1 went out like that. The margin is what an evening of use may take.
WIFI_START_BYTES = 48128 + 6188 + 10680
WIFI_MARGIN_BYTES = 8192
# The kits that are one app hold their RAM themselves.
WIFI_KIT = "full"

# A panic writes its core dump and boots again: about 15 s without an answer.
RESTART_S = 30.0
RESTART_POLL_S = 1.0
# The reset reasons of main/reset_log.cpp that are a crash. A dump the log met
# for the first time (it was cleared) is booked on that boot, whatever its reason.
CRASH_REASONS = ("PANIC", "INT_WDT", "TASK_WDT", "WDT", "CPU_LOCKUP")
_BOOT_ROW_RE = re.compile(r"#(\d+) (\S+)")

@dataclass
class Params:
    flash: str | None = field(
        default=None,
        metadata={"help": "OTA-flash this firmware image (e.g. build/CrossPad.bin) first"},
    )
    timeout: int = field(
        default=25,
        metadata={"help": "boot capture window in seconds"},
    )
    wraps: bool = field(
        default=True,
        metadata={"help": "after the boot, read WRAP_STATS over CDC and fail on a linker "
                          "wrap that was never called"},
    )
    wifi_ram: bool = field(
        default=True,
        metadata={"help": "after the boot, fail when the full kit has too little internal RAM "
                          "for the WiFi radio to start"},
    )


def evaluate(boot: BootResult, lines: list[str], optional: list[str]) -> dict[str, Any]:
    """hil_smoke.evaluate on top of Console.wait_boot: same keys, same verdict rule."""
    text = "\n".join(lines)
    data: dict[str, Any] = {
        "pass": False,
        "missing": list(boot.missing),
        "optional_missing": [m for m in optional if m not in text],
        "errors": [e["line"] for e in boot.errors],
        "fatal": [f["line"] for f in boot.fatal],
        "bootloops": int(boot.bootloops),
    }
    data["pass"] = (
        not data["missing"]
        and not data["errors"]
        and not data["fatal"]
        and data["bootloops"] == 0
    )
    return data


def read_wraps(link: Any) -> dict[str, int] | None:
    """The board's wrap counts; None on a firmware that has no WRAP_STATS."""
    try:
        return verbs.wrap_stats(link)
    except HilError as e:
        if e.code == UNKNOWN_VERB:
            return None
        if e.code != TIMEOUT:
            raise
        # No answer: a firmware that echoes without a line end (up to v1.1.1)
        # looks the same as one that is not answering at all. The next verb
        # pushes the echo out in front of its own reply.
        try:
            link.transact(ECHO_PROBE_VERB, timeout_s=1.0)
        except HilError:
            pass
        if any(line.startswith("WRAP_STATS") for line in link.unmatched()):
            return None
        raise


def write_probe(link: Any) -> str | None:
    """Make the card write something. None when it did, else why it could not."""
    errors: list[str] = []
    # A directory left by a run that died is removed by the second verb, which
    # writes as well: one of the two succeeding is a write.
    for verb in (verbs.fs_mkdir, verbs.fs_delete):
        try:
            verb(link, WRITE_PROBE_DIR)
        except HilError as e:
            errors.append(e.message)
    return "; ".join(errors) if len(errors) == 2 else None


def file_probe(link: Any) -> str | None:
    """Make the card open, close, rename and delete a file. None when it did."""
    # The payload is a line, so the link that sends lines can send it.
    crc = zlib.crc32(f"{FILE_PROBE_LINE}\n".encode())
    size = len(FILE_PROBE_LINE) + 1
    try:
        for cmd, want in ((f"FS_PUT {size} {crc:08x} {FILE_PROBE}", "FS_READY"),
                          (FILE_PROBE_LINE, "FS_OK")):
            reply = link.transact(cmd, expect=want, timeout_s=5.0)
            if not reply.line.startswith(want):
                return str(reply.line)
        verbs.fs_delete(link, FILE_PROBE)
    except HilError as e:
        return e.message
    return None


def evaluate_wraps(calls: dict[str, int] | None,
                   not_checked: dict[str, str] | None = None) -> dict[str, Any]:
    """What WRAP_STATS said: the wraps never called, and the ones not asserted."""
    if calls is None:
        return {"supported": False, "calls": {}, "zero": [], "not_checked": {}, "empty": False}
    skip = WRAPS_NOT_CHECKED if not_checked is None else not_checked
    return {
        "supported": True,
        "calls": dict(calls),
        "zero": [name for name, n in calls.items() if n == 0 and name not in skip],
        "not_checked": {name: why for name, why in skip.items() if name in calls},
        # A reply with no counts at all proves nothing about any wrap.
        "empty": not calls,
    }


def check_wraps(ctx: Context, card_mounted: bool) -> dict[str, Any]:
    """Read and judge the wrap counts of the boot that just finished.

    Never raises: a board that cannot be asked is a result ("error", with the
    exit code its cause deserves), and a board with no CDC endpoint in its USB
    profile is a check that was not made ("skipped").
    """
    try:
        link = ctx.open_cdc()
        try:
            calls = read_wraps(link)
            if calls is None:
                return evaluate_wraps(None)
            skip = dict(WRAPS_NOT_CHECKED)
            if not card_mounted:
                skip.update({name: NO_CARD for name in SD_WRAPS})
            elif WRITE_WRAP not in skip and calls.get(WRITE_WRAP) == 0:
                failed = write_probe(link)
                if failed is None:
                    calls = read_wraps(link) or calls
                else:
                    skip[WRITE_WRAP] = f"the card write that runs it failed: {failed}"
            if card_mounted and any(calls.get(name) == 0 for name in FILE_WRAPS):
                failed = file_probe(link)
                if failed is None:
                    calls = read_wraps(link) or calls
                else:
                    skip.update({name: f"the file that runs it failed: {failed}"
                                 for name in FILE_WRAPS if calls.get(name) == 0})
            return evaluate_wraps(calls, skip)
        finally:
            link.close()
    except HilError as e:
        if e.code == NO_CDC_IN_AUDIO_MODE:
            return {"skipped": "no CDC endpoint in the MIDI+UAC2 profile"}
        return {"error": f"{e.code}: {e.message}",
                "exit_code": 2 if e.code in ENV_EXIT_CODES else 1}


def _wraps_ok(wraps: dict[str, Any] | None) -> bool:
    if wraps is None or "skipped" in wraps:
        return True
    if "error" in wraps:
        return False
    return not wraps["supported"] or (not wraps["zero"] and not wraps["empty"])


def _wraps_summary(wraps: dict[str, Any] | None) -> list[str]:
    if wraps is None:
        return []
    if "error" in wraps:
        return [f"WRAP_STATS FAILED: {wraps['error']}"]
    if "skipped" in wraps:
        return [f"note: linker wraps not checked: {wraps['skipped']}"]
    if not wraps["supported"]:
        return ["note: linker wraps not checked: this firmware has no WRAP_STATS"]
    lines = [f"WRAP NEVER CALLED: {name} (calls since boot = 0)" for name in wraps["zero"]]
    if wraps["empty"]:
        lines.append("WRAP_STATS FAILED: the reply lists no wrap")
    for name, why in wraps["not_checked"].items():
        lines.append(f"note: wrap not checked: {name}={wraps['calls'][name]} ({why})")
    return lines


def evaluate_wifi_ram(status: dict[str, Any], mem: dict[str, Any]) -> dict[str, Any]:
    """Whether the radio fits: judged on what was free when a start was asked
    for in this boot, else on what is free now. A radio that is on holds its
    memory, so `MEM` says nothing then."""
    free = int(status.get("int_init") or 0) or int(mem["int_free"])
    room = free - WIFI_START_BYTES
    refused = status.get("state") == "failed" and status.get("fail") == "no_mem"
    return {"free": free, "room": room, "refused": refused,
            "ok": not refused and room >= WIFI_MARGIN_BYTES}


def check_wifi_ram(ctx: Context, has_verbs: bool = False) -> dict[str, Any]:
    """Read and judge the RAM left for WiFi; never raises, like check_wraps().

    ``has_verbs``: this firmware is known to have FW_SLOTS and WIFI_STATUS (it
    answered WRAP_STATS, which came later), so no answer is a failure."""
    try:
        link = ctx.open_cdc()
        try:
            kit = next((s["kit"] for s in verbs.fw_slots(link)["slots"] if s["running"]), None)
            if kit != WIFI_KIT:
                return {"skipped": f"the running firmware is the {kit} kit"}
            return evaluate_wifi_ram(verbs.wifi_status(link), verbs.mem(link))
        finally:
            link.close()
    except HilError as e:
        if e.code == NO_CDC_IN_AUDIO_MODE:
            return {"skipped": "no CDC endpoint in the MIDI+UAC2 profile"}
        if e.code in (UNKNOWN_VERB, NOT_SUPPORTED) and not has_verbs:
            return {"skipped": "this firmware has no FW_SLOTS or WIFI_STATUS"}
        return {"error": f"{e.code}: {e.message}",
                "exit_code": 2 if e.code in ENV_EXIT_CODES else 1}


def read_crash(link: Any) -> dict[str, Any]:
    """Whether the boot that is running now came up from a crash."""
    reply = link.transact("RESET_LOG", "RSTLOG:")
    row = next((m for m in map(_BOOT_ROW_RE.search, reply.more_lines) if m), None)
    if row is None:
        raise HilError(TIMEOUT, "RESET_LOG: no row for this boot", line=reply.line)
    boot, reason = int(row.group(1)), row.group(2)
    dump = int((reply.parsed or {}).get("coredump_seq") or 0)
    out: dict[str, Any] = {"crashed": reason in CRASH_REASONS, "boot": boot,
                           "coredump_boot": dump}
    if out["crashed"]:
        out["reason"] = reason
        if dump == boot:
            info = verbs.coredump_info(link)
            out.update(line=info["line"], backtrace=info["backtrace"])
    return out


def check_crash(ctx: Context) -> dict[str, Any]:
    """read_crash(), asked until the board answers: one that is restarting is
    away for a while. Never raises, like check_wraps()."""
    deadline = time.monotonic() + RESTART_S
    while True:
        try:
            link = ctx.open_cdc()
            try:
                return read_crash(link)
            finally:
                link.close()
        except HilError as e:
            if e.code in (UNKNOWN_VERB, NOT_SUPPORTED):
                return {"skipped": "this firmware has no RESET_LOG"}
            if e.code == NO_CDC_IN_AUDIO_MODE:
                return {"skipped": "no CDC endpoint in the MIDI+UAC2 profile"}
            if e.code == PORT_BUSY or time.monotonic() >= deadline:
                return {"error": f"{e.code}: {e.message}",
                        "exit_code": 2 if e.code in ENV_EXIT_CODES else 1}
        ctx.cancelled.wait(RESTART_POLL_S)
        ctx.check_cancelled()


def _crash_summary(crash: dict[str, Any] | None) -> list[str]:
    if crash is None:
        return []
    if "error" in crash:
        return [f"RESET_LOG FAILED: {crash['error']}"]
    if "skipped" in crash:
        return [f"note: a crash after the boot not checked: {crash['skipped']}"]
    if not crash["crashed"]:
        return []
    said = crash.get("line") or f"reset reason {crash['reason']}, no core dump"
    return [f"CRASHED AFTER THE BOOT: {said}", *filter(None, [crash.get("backtrace")])]


def _wifi_ram_summary(ram: dict[str, Any] | None) -> list[str]:
    if ram is None:
        return []
    if "error" in ram:
        return [f"WIFI RAM FAILED: {ram['error']}"]
    if "skipped" in ram:
        return [f"note: RAM for WiFi not checked: {ram['skipped']}"]
    where = (f"{ram['free']} B of internal RAM free, a start needs {WIFI_START_BYTES} "
             f"({ram['room']:+d}, at least {WIFI_MARGIN_BYTES:+d} wanted)")
    if ram["refused"]:
        return [f"WIFI DOES NOT START: no_mem; {where}"]
    return [f"wifi ram: {where}"] if ram["ok"] else [f"TOO LITTLE RAM FOR WIFI: {where}"]


def _summary(data: dict[str, Any]) -> str:
    """The lines hil_smoke.main printed in non-JSON mode."""
    lines: list[str] = []
    for m in data["missing"]:
        lines.append(f"MISSING MARKER: {m}")
    for m in data["optional_missing"]:
        lines.append(f"note: optional marker absent: {m}")
    for e in data["errors"]:
        lines.append(f"ERROR LINE: {e}")
    for f in data["fatal"]:
        lines.append(f"FATAL: {f}")
    if data["bootloops"]:
        lines.append(f"BOOT LOOP: device reset {data['bootloops']} extra time(s)")
    lines.extend(_wraps_summary(data.get("wraps")))
    lines.extend(_wifi_ram_summary(data.get("wifi_ram")))
    lines.extend(_crash_summary(data.get("crash")))
    lines.append("HIL SMOKE: PASS" if data["pass"] else "HIL SMOKE: FAIL")
    return "\n".join(lines)


class SmokeScenario:
    name = "smoke"
    Params = Params
    description = ("reset, capture the boot log, check markers / E-lines / fatals / boot loops, "
                   "then that every linker wrap was called, that WiFi has the RAM to start and "
                   "that the board did not crash meanwhile")

    def run(self, ctx: Context, params: Params, progress: Progress) -> Report:
        try:
            console_log = ctx.workdir / "console.log"
            artifacts = [Artifact(path=str(console_log), mime="text/plain", role="console")]
            flash_result: dict[str, Any] | None = None

            if params.flash is not None:
                progress(0, 4, f"flashing {params.flash}")
                try:
                    flash_result = flash(
                        ctx.device, Path(params.flash), transport="ota", wait_boot=False
                    )
                except HilError as e:
                    return Report(
                        passed=False,
                        summary=f"FLASH FAILED: {e.message}",
                        data={
                            "pass": False, "missing": [], "optional_missing": [],
                            "errors": [], "fatal": [], "bootloops": 0,
                            "flash_error": e.to_dict(),
                        },
                        artifacts=[],
                        exit_code=2,
                    )
                ctx.cancelled.wait(POST_FLASH_S)
                ctx.check_cancelled()

            markers = load_knowledge("markers")
            boot_markers: list[str] = list(markers["boot_markers"])
            optional: list[str] = list(markers.get("optional", []))

            progress(1, 4, "resetting device and capturing boot")
            console = ctx.open_console(reset=True)
            try:
                boot = console.wait_boot(timeout_s=float(params.timeout), settle_s=SETTLE_S)
                ctx.check_cancelled()
                captured = console.read(since_seq=0, limit=50_000)
                port = console.snapshot()["port"]
            finally:
                console.close()

            progress(2, 4, "evaluating")
            lines = [line for _seq, line in captured.lines]
            # hil_smoke.capture_boot: no BOOT_MARKER at all means the wrong port or
            # a dead board, which is an environment failure, not a failed boot.
            saw_banner = any(any(m in line for m in boot_markers) for line in lines)
            if not saw_banner:
                data = {
                    "pass": False, "missing": list(boot.missing), "optional_missing": optional,
                    "errors": [], "fatal": [], "bootloops": 0,
                    "seconds": boot.seconds, "port": port,
                }
                if flash_result is not None:
                    data["flash"] = flash_result.get("flash")
                return Report(
                    passed=False,
                    summary="No boot banner on the console port — is the device connected, "
                            "and is the STM32 bridge VCP (0x0483:0x5740) the console?",
                    data=data,
                    artifacts=artifacts,
                    exit_code=2,
                )

            data = evaluate(boot, lines, optional)
            data["seconds"] = boot.seconds
            data["port"] = port
            if flash_result is not None:
                data["flash"] = flash_result.get("flash")
            exit_code = 0 if data["pass"] else 1
            if params.wraps and data["pass"]:
                # Only after a boot that passed: a board that did not come up
                # has nothing to say about its wraps, and the boot is the finding.
                progress(3, 4, "reading the linker wraps' call counts")
                wraps = check_wraps(ctx, any(SD_MOUNT_MARKER in line for line in lines))
                data["wraps"] = wraps
                if not _wraps_ok(wraps):
                    data["pass"] = False
                    exit_code = int(wraps.get("exit_code", 1))
            if params.wifi_ram and data["pass"]:
                wraps = data.get("wraps", {})
                # Older than WRAP_STATS, and it may answer an unknown verb with
                # nothing at all; without a CDC endpoint the wraps said so.
                ram = ({"skipped": "this firmware is too old to say"}
                       if wraps.get("supported") is False
                       else {"skipped": wraps["skipped"]} if "skipped" in wraps
                       else check_wifi_ram(ctx, has_verbs="wraps" in data))
                data["wifi_ram"] = ram
                if "error" in ram or not ram.get("ok", True):
                    data["pass"] = False
                    exit_code = int(ram.get("exit_code", 1))
            asked = data.get("wraps") or data.get("wifi_ram")
            if asked and "skipped" not in asked and asked.get("supported") is not False:
                # Last, and also when a check above failed: a crash is why.
                crash = check_crash(ctx)
                data["crash"] = crash
                if crash.get("crashed"):
                    data["pass"] = False
                    exit_code = 1
                elif "error" in crash and data["pass"]:
                    data["pass"] = False
                    exit_code = int(crash["exit_code"])
            progress(4, 4, "done")
            return Report(
                passed=data["pass"],
                summary=_summary(data),
                data=data,
                artifacts=artifacts,
                exit_code=exit_code,
            )


        finally:
            ctx.close_all()
SCENARIO = register(SmokeScenario())
