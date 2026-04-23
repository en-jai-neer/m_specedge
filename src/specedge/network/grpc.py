import asyncio
import os
import time as _time
from typing import Optional

import grpc.aio
import torch

import log
from specedge_grpc import specedge_pb2, specedge_pb2_grpc
from util import decode, encode

_logger = log.get_logger()
_PROFILE = os.environ.get("SPECEDGE_PROFILE", "0") == "1"
_SKIP_MASK = os.environ.get("SPECEDGE_SKIP_MASK", "0") == "1"
_BITMASK = os.environ.get("SPECEDGE_BITMASK", "0") == "1"


class GrpcClientController:
    def __init__(self, host: str, device: torch.device, additional_latency_ms: int = 0) -> None:
        self.client_idx = 0

        self._host = host
        self._device = device
        self._additional_latency_ms = additional_latency_ms
        self._channel = grpc.aio.insecure_channel(self._host)
        self._stub = specedge_pb2_grpc.SpecEdgeServiceStub(self._channel)

    def build_request(
        self,
        client_idx: int,
        req_idx: int,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache_seq_indices: torch.Tensor,
        attention_mask: torch.Tensor,
        parent_indices: torch.Tensor,
        prefill: bool = False,
        prefix: Optional[str] = None,
        gap_token_ids: Optional[torch.Tensor] = None,
        gap_start_position: int = 0,
        speculative: bool = False,
        speculative_token_id: Optional[torch.Tensor] = None,
    ):
        """Encode tensors and build protobuf request (synchronous, no network)."""
        input_ids_encoded = encode(input_ids)
        position_ids_encoded = encode(position_ids)
        cache_seq_indices_encoded = encode(cache_seq_indices)
        if _SKIP_MASK and not prefill:
            attention_mask_encoded = b""
        elif _BITMASK and not prefill:
            import numpy as np
            mask_bool = attention_mask.flatten().cpu().to(torch.uint8).numpy()
            attention_mask_encoded = np.packbits(mask_bool, bitorder='big').tobytes()
        else:
            attention_mask_encoded = encode(attention_mask)
        parent_indices_encoded = encode(parent_indices)
        gap_encoded = encode(gap_token_ids) if gap_token_ids is not None else b""
        spec_token_encoded = speculative_token_id if isinstance(speculative_token_id, bytes) else (encode(speculative_token_id) if speculative_token_id is not None else b"")

        return specedge_pb2.ValidateRequest(
            client_idx=client_idx,
            req_idx=req_idx,
            input_ids=input_ids_encoded,
            position_ids=position_ids_encoded,
            cache_seq_indices=cache_seq_indices_encoded,
            parent_indices=parent_indices_encoded,
            attention_mask=attention_mask_encoded,
            prefill=prefill,
            prefix=prefix,
            gap_token_ids=gap_encoded,
            gap_start_position=gap_start_position,
            speculative=speculative,
            speculative_token_id=spec_token_encoded,
        )

    def initiate_request(self, request):
        """Start gRPC call immediately (synchronous, no await). Returns call object."""
        return self._stub.Validate(request)  # gRPC sends NOW, returns UnaryUnaryCall

    async def send_request(self, request, n_input: int = 0):
        """Send pre-built protobuf request and decode response (async)."""
        resp = await self._stub.Validate(request)

        gap_corrected = None
        if resp.gap_total > 0 and resp.gap_corrected_id:
            gap_corrected = decode(
                resp.gap_corrected_id, device=self._device,
                dtype=torch.long, shape=1,
            )

        if resp.gap_total > 0:
            selection = torch.zeros(n_input, dtype=torch.long, device=self._device)
        elif not resp.selection:
            selection = torch.tensor([], dtype=torch.long, device=self._device)
        else:
            selection = decode(resp.selection, device=self._device, dtype=torch.long, shape=n_input)

        return (
            selection,
            resp.prefill,
            resp.server_e2e_ms,
            resp.gap_accepted,
            resp.gap_total,
            gap_corrected,
            resp.speculative_verified,
            resp.speculative_selection,
        )

    async def request(
        self,
        client_idx: int,
        req_idx: int,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache_seq_indices: torch.Tensor,
        attention_mask: torch.Tensor,
        parent_indices: torch.Tensor,
        prefill: bool = False,
        prefix: Optional[str] = None,
        gap_token_ids: Optional[torch.Tensor] = None,
        gap_start_position: int = 0,
        speculative: bool = False,
        speculative_token_id: Optional[torch.Tensor] = None,
    ):
        if prefill and prefix is None and gap_token_ids is None:
            raise ValueError("Prefix or gap_token_ids must be provided for prefill requests.")

        if _PROFILE:
            _t0 = _time.perf_counter()

        request = self.build_request(
            client_idx=client_idx, req_idx=req_idx,
            input_ids=input_ids, position_ids=position_ids,
            cache_seq_indices=cache_seq_indices, attention_mask=attention_mask,
            parent_indices=parent_indices, prefill=prefill, prefix=prefix,
            gap_token_ids=gap_token_ids, gap_start_position=gap_start_position,
            speculative=speculative, speculative_token_id=speculative_token_id,
        )

        if _PROFILE:
            _t1 = _time.perf_counter()
            _encode_ms = (_t1 - _t0) * 1000
            req_size_kb = request.ByteSize() / 1024

        resp = await self._stub.Validate(request)

        if _PROFILE:
            _t3 = _time.perf_counter()
            _rpc_ms = (_t3 - _t2) * 1000

        gap_corrected = None
        if resp.gap_total > 0 and resp.gap_corrected_id:
            gap_corrected = decode(
                resp.gap_corrected_id, device=self._device,
                dtype=torch.long, shape=1,
            )

        # For gap-only requests, selection is dummy (size 1) — skip decode
        # For pipeline-gated requests, selection is empty — return empty tensor
        if resp.gap_total > 0:
            selection = torch.zeros(input_ids.size(-1), dtype=torch.long, device=self._device)
        elif not resp.selection:
            _logger.info("GRPC_CLIENT: empty selection detected (gate response)")
            selection = torch.tensor([], dtype=torch.long, device=self._device)
        else:
            selection = decode(resp.selection, device=self._device, dtype=torch.long, shape=input_ids.size(-1))

        if _PROFILE:
            _t4 = _time.perf_counter()
            _decode_ms = (_t4 - _t3) * 1000
            _total_ms = (_t4 - _t0) * 1000

            _logger.info(
                "CLIENT_GRPC: encode=%.2fms build=%.2fms rpc=%.2fms decode=%.2fms "
                "total=%.2fms req=%.1fKB server_fwd=%.1fms overhead=%.2fms",
                _encode_ms, _build_ms, _rpc_ms, _decode_ms,
                _total_ms, req_size_kb, resp.server_e2e_ms,
                _total_ms - resp.server_e2e_ms,
            )

        return (
            selection,
            resp.prefill,
            resp.server_e2e_ms,
            resp.gap_accepted,
            resp.gap_total,
            gap_corrected,
            resp.speculative_verified,
            resp.speculative_selection,
        )
