"""A reply is read when it comes, not when the read's buffer or its timeout is full."""
from crosspad_hil.serial_open import read_some


class _Port:
    def __init__(self, held: bytes) -> None:
        self.held, self.asked = held, []

    @property
    def in_waiting(self) -> int:
        return len(self.held)

    def read(self, size: int) -> bytes:
        self.asked.append(size)
        out, self.held = self.held[:size], self.held[size:]
        return out


def test_read_some_asks_for_what_the_port_holds() -> None:
    port = _Port(b"UI: app=-\r\n")
    assert read_some(port) == b"UI: app=-\r\n"
    assert port.asked == [11]


def test_read_some_waits_for_one_byte_when_the_port_is_empty() -> None:
    port = _Port(b"")
    assert read_some(port) == b""
    assert port.asked == [1]
