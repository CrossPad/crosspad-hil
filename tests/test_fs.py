"""fs.push against a board that refuses the file part-way. No port is opened."""
from __future__ import annotations

from pathlib import Path

import pytest

from crosspad_hil import fs
from crosspad_hil.devices import Device, Ports, SerialPortInfo, UsbMode
from crosspad_hil.errors import FLASH_FAILED, HilError

QUIET_S = 0.25   # main/file_transfer.cpp FX_FAIL_QUIET_US
STALL_S = 15.0   # FX_STALL_US


class Board:
    """The CDC pipe of a board whose card refuses the first chunk.

    `settles`: it reads lines again after 250 ms of silence; older firmware
    stays in binary mode until 15 s of silence and then says so unasked.
    """

    def __init__(self, *, settles: bool) -> None:
        self.settles = settles
        self.now = 0.0
        self.last_rx = 0.0
        self.binary = False
        self.lines: list[str] = []
        self.answered: list[str] = []
        self.timeout = 10.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def write(self, data: bytes) -> int:
        if self.binary and self.settles and self.now - self.last_rx >= QUIET_S:
            self.binary = False
        self.last_rx = self.now
        if data.startswith(b"FS_PUT "):
            self.binary = True
            self.lines.append("FS_READY")
        elif not self.binary:
            self.answered.append(data.decode().strip())
            self.lines += ["FS_ROOTS: /sdcard 100 100", "FS_END"]
        elif len(data) == fs.CHUNK_SIZE and "FS_ERR write" not in self.lines:
            self.lines.append("FS_ERR write")
        return len(data)

    def readline(self) -> bytes:
        if not self.lines:
            stall_at = self.last_rx + STALL_S
            if self.binary and not self.settles and stall_at <= self.now + self.timeout:
                self.now = max(self.now, stall_at)
                self.binary = False
                return b"FS_ERR timeout\r\n"
            self.now += self.timeout
            return b""
        return (self.lines.pop(0) + "\r\n").encode()

    def close(self) -> None:
        pass


def _device() -> Device:
    cdc = SerialPortInfo(path="/dev/fake-cdc", vid=0x303A, pid=0x3456, serial="AB",
                         product="CrossPad", location="1-1")
    return Device(id="dev_ab", serial="AB", usb_mode=UsbMode.DEFAULT, ports=Ports(cdc=cdc))


@pytest.mark.parametrize("settles", [True, False], ids=["new-firmware", "old-firmware"])
def test_push_refused_midfile_leaves_the_board_reading_commands(tmp_path: Path, settles) -> None:
    board = Board(settles=settles)
    local = tmp_path / "big.bin"
    local.write_bytes(bytes(5 * fs.CHUNK_SIZE))

    with pytest.raises(HilError) as e:
        fs.push(_device(), local, "/sdcard/big.bin", serial_factory=lambda *a, **k: board,
                sleep=board.sleep, clock=board.clock)

    assert e.value.code == FLASH_FAILED and "FS_ERR write" in e.value.message
    # Whatever the caller sends next is read as a command, not stored.
    board.answered.clear()
    board.sleep(0.01)
    board.write(b"KIT_STATUS\n")
    assert board.answered == ["KIT_STATUS"]
    # A board that reads lines again is not made to wait out the old stall.
    if settles:
        assert board.now < 3.0
