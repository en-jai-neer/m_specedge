"""
Lightweight TCP client controller for SpecEdge.
Replaces gRPC (HTTP/2 + protobuf) with raw TCP + binary protocol.
Reduces communication overhead from ~50ms to ~5ms on ARM edge devices.

Protocol:
  Request:  [header 32B] [field bytes...]
  Response: [header 24B] [selection bytes] [gap_corrected bytes]

Toggle via config: network_protocol: "tcp" (vs default "grpc")
"""
import asyncio
import os
import socket
import struct
import time as _time
from typing import Optional

import torch

import log
from util import decode, encode

_logger = log.get_logger()
_PROFILE = os.environ.get("SPECEDGE_PROFILE", "0") == "1"

# Header format: client_idx(i) req_idx(i) prefill(?) gap_start(i)
#   n_input_ids(I) n_position_ids(I) n_cache_seq(I) n_parent(I) n_gap(I) n_prefix(I)
_REQ_HEADER = struct.Struct("!ii?i6I")  # 4+4+1+4+24 = 37 bytes
_RESP_HEADER = struct.Struct("!IifiiI")  # 4+4+4+4+4+4 = 24 bytes


async def _read_exact(reader: asyncio.StreamReader, n: int) -> bytes:
    """Read exactly n bytes from stream."""
    data = b""
    while len(data) < n:
        chunk = await reader.read(n - len(data))
        if not chunk:
            raise ConnectionError("Connection closed")
        data += chunk
    return data


class TcpClientController:
    def __init__(self, host: str, device: torch.device, additional_latency_ms: int = 0) -> None:
        self.client_idx = 0
        self._device = device
        self._additional_latency_ms = additional_latency_ms

        # Parse host:port
        parts = host.split(":")
        self._tcp_host = parts[0]
        self._tcp_port = int(parts[1]) + 1  # TCP on gRPC port + 1
        self._reader = None
        self._writer = None

    async def _ensure_connected(self):
        if self._reader is None:
            self._reader, self._writer = await asyncio.open_connection(
                self._tcp_host, self._tcp_port
            )
            # Disable Nagle algorithm for low-latency sends
            sock = self._writer.get_extra_info('socket')
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            _logger.info("TCP connected to %s:%d (TCP_NODELAY=1)", self._tcp_host, self._tcp_port)

    async def request(
        self,
        client_idx: int,
        req_idx: int,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache_seq_indices: torch.Tensor,
        attention_mask: torch.Tensor,  # ignored in TCP mode
        parent_indices: torch.Tensor,
        prefill: bool = False,
        prefix: Optional[str] = None,
        gap_token_ids: Optional[torch.Tensor] = None,
        gap_start_position: int = 0,
    ):
        if prefill and prefix is None and gap_token_ids is None:
            raise ValueError("Prefix or gap_token_ids must be provided for prefill requests.")

        await self._ensure_connected()

        if _PROFILE:
            _t0 = _time.perf_counter()

        # Encode tensors to raw bytes
        input_bytes = encode(input_ids)
        pos_bytes = encode(position_ids)
        css_bytes = encode(cache_seq_indices)
        parent_bytes = encode(parent_indices)
        gap_bytes = encode(gap_token_ids) if gap_token_ids is not None else b""
        prefix_bytes = prefix.encode("utf-8") if prefix else b""

        if _PROFILE:
            _t1 = _time.perf_counter()
            _encode_ms = (_t1 - _t0) * 1000

        # Build header + payload
        header = _REQ_HEADER.pack(
            client_idx, req_idx, prefill, gap_start_position,
            len(input_bytes), len(pos_bytes), len(css_bytes),
            len(parent_bytes), len(gap_bytes), len(prefix_bytes),
        )
        payload = header + input_bytes + pos_bytes + css_bytes + parent_bytes + gap_bytes + prefix_bytes
        req_size = len(payload)

        # Send
        self._writer.write(payload)
        await self._writer.drain()

        if _PROFILE:
            _t2 = _time.perf_counter()
            _send_ms = (_t2 - _t1) * 1000

        # Receive response
        resp_header = await _read_exact(self._reader, _RESP_HEADER.size)
        sel_size, prefill_cnt, server_e2e_ms, gap_accepted, gap_total, gc_size = (
            _RESP_HEADER.unpack(resp_header)
        )

        resp_body = b""
        body_size = sel_size + gc_size
        if body_size > 0:
            resp_body = await _read_exact(self._reader, body_size)

        if _PROFILE:
            _t3 = _time.perf_counter()
            _recv_ms = (_t3 - _t2) * 1000

        # Decode response
        sel_bytes = resp_body[:sel_size]
        gc_bytes = resp_body[sel_size:]

        gap_corrected = None
        if gap_total > 0 and gc_bytes:
            gap_corrected = decode(gc_bytes, device=self._device, dtype=torch.long, shape=1)

        if gap_total > 0:
            selection = torch.zeros(input_ids.size(-1), dtype=torch.long, device=self._device)
        else:
            selection = decode(sel_bytes, device=self._device, dtype=torch.long, shape=input_ids.size(-1))

        if _PROFILE:
            _t4 = _time.perf_counter()
            _decode_ms = (_t4 - _t3) * 1000
            _total_ms = (_t4 - _t0) * 1000

            _logger.info(
                "CLIENT_TCP: encode=%.2fms send=%.2fms recv=%.2fms decode=%.2fms "
                "total=%.2fms req=%.1fKB server_fwd=%.1fms overhead=%.2fms",
                _encode_ms, _send_ms, _recv_ms, _decode_ms,
                _total_ms, req_size / 1024, server_e2e_ms,
                _total_ms - server_e2e_ms,
            )

        return (
            selection,
            prefill_cnt,
            server_e2e_ms,
            gap_accepted,
            gap_total,
            gap_corrected,
        )
