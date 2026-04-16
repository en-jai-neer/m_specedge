import asyncio
from typing import Optional

import grpc.aio
import torch

from specedge_grpc import specedge_pb2, specedge_pb2_grpc
from util import decode, encode


class GrpcClientController:
    def __init__(self, host: str, device: torch.device, additional_latency_ms: int = 0) -> None:
        self.client_idx = 0

        self._host = host
        self._device = device
        self._additional_latency_ms = additional_latency_ms
        self._channel = grpc.aio.insecure_channel(self._host)
        self._stub = specedge_pb2_grpc.SpecEdgeServiceStub(self._channel)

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
    ):
        if prefill and prefix is None and gap_token_ids is None:
            raise ValueError("Prefix or gap_token_ids must be provided for prefill requests.")

        input_ids_encoded = encode(input_ids)
        position_ids_encoded = encode(position_ids)
        cache_seq_indices_encoded = encode(cache_seq_indices)
        attention_mask_encoded = encode(attention_mask)
        parent_indices_encoded = encode(parent_indices)
        gap_encoded = encode(gap_token_ids) if gap_token_ids is not None else b""

        request = specedge_pb2.ValidateRequest(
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
        )

        resp = await self._stub.Validate(request)

        gap_corrected = None
        if resp.gap_accepted > 0 and resp.gap_corrected_id:
            gap_corrected = decode(
                resp.gap_corrected_id, device=self._device,
                dtype=torch.long, shape=1,
            )

        # For gap-only requests, selection is dummy (size 1) — skip decode
        if resp.gap_total > 0:
            selection = torch.zeros(input_ids.size(-1), dtype=torch.long, device=self._device)
        else:
            selection = decode(resp.selection, device=self._device, dtype=torch.long, shape=input_ids.size(-1))

        return (
            selection,
            resp.prefill,
            resp.server_e2e_ms,
            resp.gap_accepted,
            resp.gap_total,
            gap_corrected,
        )
