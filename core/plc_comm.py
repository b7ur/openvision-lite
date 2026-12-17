"""PLC communication abstraction and TCP/IP client for OpenVision-Lite.

Provides:
- BasePlcClient: abstract interface for PLC communication backends
- TCPPlcClient: short-lived TCP client sending `OK,<score>\\n` or `NG,<score>\\n`
- SiemensS7PlcClient / MitsubishiMcPlcClient: reserved stubs for future industrial PLC protocols
"""

from __future__ import annotations

import socket
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class PlcSendStatus:
    """Result of a PLC communication attempt."""

    success: bool
    payload: str
    message: str


class BasePlcClient(ABC):
    """Abstract base class for PLC communication clients."""

    @abstractmethod
    def send_result(self, is_ok: bool, score: float) -> PlcSendStatus:
        """Send inspection judgment (OK/NG) and anomaly score to PLC."""

    @abstractmethod
    def test_connection(self) -> PlcSendStatus:
        """Verify reachability of the target PLC."""


class TCPPlcClient(BasePlcClient):
    """Short-lived TCP/IP client for sending OK/NG inspection signals.

    Opens a TCP connection per send and closes cleanly afterward to avoid
    stale sockets when a PLC restarts or drops idle connections.
    All socket exceptions are caught so PLC outages never crash the vision pipeline.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9000,
        timeout: float = 2.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)

    def update_config(self, host: str, port: int, timeout: float = 2.0) -> None:
        self.host = host.strip()
        self.port = int(port)
        self.timeout = float(timeout)

    @staticmethod
    def format_payload(is_ok: bool, score: float) -> str:
        label = "OK" if is_ok else "NG"
        return f"{label},{score:.4f}\n"

    def send_result(self, is_ok: bool, score: float) -> PlcSendStatus:
        payload = self.format_payload(is_ok=is_ok, score=score)
        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
                sock.settimeout(self.timeout)
                sock.sendall(payload.encode("utf-8"))
            return PlcSendStatus(
                success=True,
                payload=payload.strip(),
                message=f"已发送至 {self.host}:{self.port} -> {payload.strip()}",
            )
        except socket.timeout:
            return PlcSendStatus(
                success=False,
                payload=payload.strip(),
                message=f"PLC 连接超时 ({self.host}:{self.port}, timeout={self.timeout}s)",
            )
        except OSError as exc:
            return PlcSendStatus(
                success=False,
                payload=payload.strip(),
                message=f"PLC 通信失败 ({self.host}:{self.port}): {exc}",
            )

    def test_connection(self) -> PlcSendStatus:
        return self.send_result(is_ok=True, score=0.0)


class SiemensS7PlcClient(BasePlcClient):
    """Reserved stub for Siemens S7 protocol (e.g., snap7 / python-snap7, MIT)."""

    def __init__(self, host: str, rack: int = 0, slot: int = 1, db_number: int = 1) -> None:
        self.host = host
        self.rack = rack
        self.slot = slot
        self.db_number = db_number

    def send_result(self, is_ok: bool, score: float) -> PlcSendStatus:
        raise NotImplementedError("SiemensS7PlcClient is a reserved stub.")

    def test_connection(self) -> PlcSendStatus:
        raise NotImplementedError("SiemensS7PlcClient is a reserved stub.")


class MitsubishiMcPlcClient(BasePlcClient):
    """Reserved stub for Mitsubishi MC protocol (e.g., pymcprotocol, MIT)."""

    def __init__(self, host: str, port: int = 5000) -> None:
        self.host = host
        self.port = port

    def send_result(self, is_ok: bool, score: float) -> PlcSendStatus:
        raise NotImplementedError("MitsubishiMcPlcClient is a reserved stub.")

    def test_connection(self) -> PlcSendStatus:
        raise NotImplementedError("MitsubishiMcPlcClient is a reserved stub.")
