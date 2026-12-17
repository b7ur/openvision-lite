"""Mock PLC TCP server for local end-to-end verification.

Listens on 127.0.0.1:9000 by default and prints every received OK/NG signal with a timestamp.
"""

from __future__ import annotations

import argparse
import datetime
import socket
import threading


def _handle_client(conn: socket.socket, addr: tuple[str, int]) -> None:
    with conn:
        data = b""
        while True:
            chunk = conn.recv(1024)
            if not chunk:
                break
            data += chunk
            if b"\n" in data:
                break
        text = data.decode("utf-8", errors="replace").strip()
        if text:
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            print(f"[{ts}] [PLC RECV from {addr[0]}:{addr[1]}] {text}", flush=True)


def run_server(host: str = "127.0.0.1", port: int = 9000) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen(16)
        print(f"Mock PLC Server listening on {host}:{port} ...", flush=True)
        try:
            while True:
                conn, addr = server.accept()
                t = threading.Thread(target=_handle_client, args=(conn, addr), daemon=True)
                t.start()
        except KeyboardInterrupt:
            print("\nMock PLC Server stopped.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mock PLC TCP Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
