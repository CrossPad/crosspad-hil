"""Boot smoke test — port of platform-idf/tools/hil_smoke.py.

Resets the device through the STM32 VCP bridge (esptool-style DTR/RTS pulse —
the bridge turns it into EN/IO0), captures the boot log and asserts:

  * every required marker appears (knowledge/markers.yaml `required`),
  * no E-level line outside the allow-list (`error_allow`),
  * no Guru Meditation / abort / assert / boot loop (`fatal_patterns`),
  * every function the firmware replaces at link time was called (CDC
    `WRAP_STATS` after the boot; the card's write wrap after one directory
    made and removed on the card; see WRAPS_NOT_CHECKED below).

Exit code 0 = PASS, 1 = FAIL, 2 = no boot banner at all / flash failed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from crosspad_hil import verbs
from crosspad_hil.console import BootResult
from crosspad_hil.errors import NO_CDC_IN_AUDIO_MODE, TIMEOUT, UNKNOWN_VERB, HilError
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
SD_WRAPS: tuple[str, ...] = ("sdmmc_card_init", "sdmmc_read_sectors", "sdmmc_write_sectors")
SD_MOUNT_MARKER = "SD Card mounted successfully"
NO_CARD = "no card mounted in this boot"
# A boot only reads the card (measured: sdmmc_write_sectors=0 after it), so
# smoke makes one directory there and removes it: six sector writes and four.
WRITE_WRAP = "sdmmc_write_sectors"
WRITE_PROBE_DIR = "/sdcard/.hil_wrap_probe"
# The echo of a verb the firmware does not have, on releases up to v1.1.1: sent
# without a line end, so it arrives glued to the front of the next reply.
ECHO_PROBE_VERB = "CDC_STATS"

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
    lines.append("HIL SMOKE: PASS" if data["pass"] else "HIL SMOKE: FAIL")
    return "\n".join(lines)


class SmokeScenario:
    name = "smoke"
    Params = Params
    description = ("reset, capture the boot log, check markers / E-lines / fatals / boot loops, "
                   "then that every linker wrap was called")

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
