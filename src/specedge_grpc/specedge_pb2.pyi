from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Optional as _Optional

DESCRIPTOR: _descriptor.FileDescriptor

class ValidateRequest(_message.Message):
    __slots__ = ("client_idx", "req_idx", "input_ids", "position_ids", "cache_seq_indices", "parent_indices", "attention_mask", "prefill", "prefix", "gap_token_ids", "gap_start_position", "speculative", "speculative_token_id", "speculative_input_ids", "speculative_position_ids", "speculative_cache_seq", "speculative_parent_indices", "speculative_attention_mask")
    CLIENT_IDX_FIELD_NUMBER: _ClassVar[int]
    REQ_IDX_FIELD_NUMBER: _ClassVar[int]
    INPUT_IDS_FIELD_NUMBER: _ClassVar[int]
    POSITION_IDS_FIELD_NUMBER: _ClassVar[int]
    CACHE_SEQ_INDICES_FIELD_NUMBER: _ClassVar[int]
    PARENT_INDICES_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_MASK_FIELD_NUMBER: _ClassVar[int]
    PREFILL_FIELD_NUMBER: _ClassVar[int]
    PREFIX_FIELD_NUMBER: _ClassVar[int]
    GAP_TOKEN_IDS_FIELD_NUMBER: _ClassVar[int]
    GAP_START_POSITION_FIELD_NUMBER: _ClassVar[int]
    SPECULATIVE_FIELD_NUMBER: _ClassVar[int]
    SPECULATIVE_TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    SPECULATIVE_INPUT_IDS_FIELD_NUMBER: _ClassVar[int]
    SPECULATIVE_POSITION_IDS_FIELD_NUMBER: _ClassVar[int]
    SPECULATIVE_CACHE_SEQ_FIELD_NUMBER: _ClassVar[int]
    SPECULATIVE_PARENT_INDICES_FIELD_NUMBER: _ClassVar[int]
    SPECULATIVE_ATTENTION_MASK_FIELD_NUMBER: _ClassVar[int]
    client_idx: int
    req_idx: int
    input_ids: bytes
    position_ids: bytes
    cache_seq_indices: bytes
    parent_indices: bytes
    attention_mask: bytes
    prefill: bool
    prefix: str
    gap_token_ids: bytes
    gap_start_position: int
    speculative: bool
    speculative_token_id: bytes
    speculative_input_ids: bytes
    speculative_position_ids: bytes
    speculative_cache_seq: bytes
    speculative_parent_indices: bytes
    speculative_attention_mask: bytes
    def __init__(self, client_idx: _Optional[int] = ..., req_idx: _Optional[int] = ..., input_ids: _Optional[bytes] = ..., position_ids: _Optional[bytes] = ..., cache_seq_indices: _Optional[bytes] = ..., parent_indices: _Optional[bytes] = ..., attention_mask: _Optional[bytes] = ..., prefill: bool = ..., prefix: _Optional[str] = ..., gap_token_ids: _Optional[bytes] = ..., gap_start_position: _Optional[int] = ..., speculative: bool = ..., speculative_token_id: _Optional[bytes] = ..., speculative_input_ids: _Optional[bytes] = ..., speculative_position_ids: _Optional[bytes] = ..., speculative_cache_seq: _Optional[bytes] = ..., speculative_parent_indices: _Optional[bytes] = ..., speculative_attention_mask: _Optional[bytes] = ...) -> None: ...

class ValidateResponse(_message.Message):
    __slots__ = ("selection", "prefill", "server_e2e_ms", "gap_accepted", "gap_total", "gap_corrected_id", "speculative_verified", "speculative_selection")
    SELECTION_FIELD_NUMBER: _ClassVar[int]
    PREFILL_FIELD_NUMBER: _ClassVar[int]
    SERVER_E2E_MS_FIELD_NUMBER: _ClassVar[int]
    GAP_ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    GAP_TOTAL_FIELD_NUMBER: _ClassVar[int]
    GAP_CORRECTED_ID_FIELD_NUMBER: _ClassVar[int]
    SPECULATIVE_VERIFIED_FIELD_NUMBER: _ClassVar[int]
    SPECULATIVE_SELECTION_FIELD_NUMBER: _ClassVar[int]
    selection: bytes
    prefill: int
    server_e2e_ms: float
    gap_accepted: int
    gap_total: int
    gap_corrected_id: bytes
    speculative_verified: bool
    speculative_selection: bytes
    def __init__(self, selection: _Optional[bytes] = ..., prefill: _Optional[int] = ..., server_e2e_ms: _Optional[float] = ..., gap_accepted: _Optional[int] = ..., gap_total: _Optional[int] = ..., gap_corrected_id: _Optional[bytes] = ..., speculative_verified: bool = ..., speculative_selection: _Optional[bytes] = ...) -> None: ...

class SyncRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class SyncResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...
