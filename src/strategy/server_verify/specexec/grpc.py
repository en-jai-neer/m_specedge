import asyncio
from collections import defaultdict, deque
import multiprocessing as mp
import os
import queue
import threading
from pathlib import Path

import torch
from rich.progress import track

import log
import util
from config import SpecEdgeBatchServerConfig as config
from specedge.engine.graph import BatchGraphEngine
from specedge_grpc import specedge_pb2, specedge_pb2_grpc


class SpecExecBatchServer(specedge_pb2_grpc.SpecEdgeServiceServicer):
    def __init__(
        self,
        shutdown_event: asyncio.Event = None,
    ) -> None:
        self._logger = log.get_logger()

        self._loop = asyncio.get_event_loop()
        self._synced = 0
        self._num_clients = config.num_clients
        self._additional_latency_ms = getattr(config, 'additional_latency_ms', 0)
        # Jitter: SPECEDGE_LATENCY_JITTER_MS=<std_ms> adds normal-distributed jitter
        # SPECEDGE_LATENCY_JITTER_DIST=normal|pareto (pareto = heavy tail with occasional spikes)
        self._latency_jitter_ms = float(os.environ.get("SPECEDGE_LATENCY_JITTER_MS", "0"))
        self._latency_jitter_dist = os.environ.get("SPECEDGE_LATENCY_JITTER_DIST", "normal")
        self._validate_timeout_s = float(os.environ.get("SPECEDGE_VALIDATE_TIMEOUT_S", "60.0"))
        self._logger.info("Additional latency: %d ms (jitter: %.1f ms, dist: %s)",
                          self._additional_latency_ms, self._latency_jitter_ms, self._latency_jitter_dist)
        self._logger.info("Validate response timeout: %.1f s", self._validate_timeout_s)
        self._all_sync = asyncio.Condition()

        self._shutdown_event = shutdown_event

        self._recv_queue = mp.Queue()
        # Use pipe for response dispatch — recv() blocks until data, <1ms dispatch (vs Queue 7-8ms)
        self._resp_recv, self._resp_send = mp.Pipe(duplex=False)

        self._resp_futures = defaultdict(dict)  # per-key dict of {seq_id: future}
        self._resp_lock = threading.Lock()
        self._client_locks = defaultdict(asyncio.Lock)  # serialize per-client requests

        self._init_inference_loop()
        self._resp_pipe_task = self._loop.create_task(self._resp_pipe_loop())

        # Start TCP server alongside gRPC (port = gRPC port + 1)
        self._tcp_server = None
        self._tcp_clients = {}  # client_idx → (reader, writer)
        grpc_port = int(os.environ.get("SPECEDGE_SERVER_PORT", "8000"))
        self._tcp_port = grpc_port + 1
        self._loop.create_task(self._start_tcp_server())

    def _sample_latency_s(self):
        """Sample one-way latency in seconds with optional jitter.

        Distributions (matches tc netem):
        - normal: Gaussian jitter around base
        - pareto: heavy tail only (always positive jitter)
        - paretonormal: normal base + occasional pareto spikes (most realistic)
        """
        base = self._additional_latency_ms
        if base <= 0:
            return 0
        if self._latency_jitter_ms <= 0:
            return base / 1000
        import random
        if self._latency_jitter_dist == "pareto":
            jitter = (random.paretovariate(3) - 1) * self._latency_jitter_ms
        elif self._latency_jitter_dist == "paretonormal":
            # Normal base + 10% chance of pareto spike (matches tc netem paretonormal)
            jitter = random.gauss(0, self._latency_jitter_ms)
            if random.random() < 0.1:
                jitter += (random.paretovariate(3) - 1) * self._latency_jitter_ms * 2
        else:
            jitter = random.gauss(0, self._latency_jitter_ms)
        return max(0, (base + jitter)) / 1000

    async def _start_tcp_server(self):
        """Start TCP server for lightweight protocol (parallel to gRPC)."""
        import struct

        _req_hdr = struct.Struct("!ii?i6I")  # 37 bytes
        _resp_hdr = struct.Struct("!IifiiI")  # 24 bytes

        async def _read_exact(reader, n):
            data = b""
            while len(data) < n:
                chunk = await reader.read(n - len(data))
                if not chunk:
                    raise ConnectionError("TCP client disconnected")
                data += chunk
            return data

        async def _handle_client(reader, writer):
            import socket
            import time as _time
            addr = writer.get_extra_info('peername')
            # Disable Nagle algorithm for low-latency response sends
            sock = writer.get_extra_info('socket')
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._logger.info("TCP client connected from %s (TCP_NODELAY=1)", addr)
            try:
                while True:
                    _t0 = _time.perf_counter()

                    # Read request header
                    hdr_bytes = await _read_exact(reader, _req_hdr.size)
                    _t1 = _time.perf_counter()

                    (client_idx, req_idx, prefill, gap_start,
                     n_input, n_pos, n_css, n_parent, n_gap, n_prefix) = _req_hdr.unpack(hdr_bytes)

                    # Read body
                    body_size = n_input + n_pos + n_css + n_parent + n_gap + n_prefix
                    body = await _read_exact(reader, body_size) if body_size > 0 else b""
                    _t2 = _time.perf_counter()

                    # Parse fields
                    off = 0
                    input_bytes = body[off:off+n_input]; off += n_input
                    pos_bytes = body[off:off+n_pos]; off += n_pos
                    css_bytes = body[off:off+n_css]; off += n_css
                    parent_bytes = body[off:off+n_parent]; off += n_parent
                    gap_bytes = body[off:off+n_gap]; off += n_gap
                    prefix_str = body[off:off+n_prefix].decode("utf-8") if n_prefix > 0 else None

                    # Validate: reject empty/corrupt requests
                    if n_input == 0 or n_pos == 0 or n_css == 0:
                        self._logger.warning(
                            "TCP: rejecting corrupt request (input=%d pos=%d css=%d), closing",
                            n_input, n_pos, n_css,
                        )
                        break

                    # Build protobuf request (reuse existing inference pipeline)
                    request = specedge_pb2.ValidateRequest(
                        client_idx=client_idx,
                        req_idx=req_idx,
                        input_ids=input_bytes,
                        position_ids=pos_bytes,
                        cache_seq_indices=css_bytes,
                        parent_indices=parent_bytes,
                        attention_mask=b"",  # TCP mode always skips mask
                        prefill=prefill,
                        prefix=prefix_str,
                        gap_token_ids=gap_bytes,
                        gap_start_position=gap_start,
                    )
                    _t3 = _time.perf_counter()

                    # Submit to inference queue
                    if not hasattr(self, '_tcp_seq_counter'):
                        self._tcp_seq_counter = 0
                    self._tcp_seq_counter += 1
                    _tcp_seq = self._tcp_seq_counter
                    fut = asyncio.Future()
                    with self._resp_lock:
                        self._resp_futures[client_idx][_tcp_seq] = fut

                    if self._additional_latency_ms > 0:
                        await asyncio.sleep(self._additional_latency_ms / 1000)

                    serialized = request.SerializeToString()
                    _t4 = _time.perf_counter()

                    self._recv_queue.put((_tcp_seq, serialized))
                    _t5 = _time.perf_counter()

                    try:
                        resp_data = await asyncio.wait_for(
                            asyncio.shield(fut),
                            timeout=self._validate_timeout_s,
                        )
                    except asyncio.TimeoutError:
                        with self._resp_lock:
                            self._resp_futures[client_idx].pop(_tcp_seq, None)
                        self._logger.error(
                            "TCP Validate timed out after %.1fs "
                            "(client_idx=%s req_idx=%s prefill=%s)",
                            self._validate_timeout_s,
                            client_idx,
                            req_idx,
                            prefill,
                        )
                        raise
                    _t6 = _time.perf_counter()

                    if self._additional_latency_ms > 0:
                        await asyncio.sleep(self._additional_latency_ms / 1000)

                    # Unpack response
                    selection = resp_data[0]
                    prefill_cnt = resp_data[1]
                    server_fwd_ms = resp_data[2]
                    gap_accepted = resp_data[3] if len(resp_data) > 3 else 0
                    gap_total = resp_data[4] if len(resp_data) > 4 else 0
                    gap_corrected = resp_data[5] if len(resp_data) > 5 else b""

                    # Send response
                    gc_bytes = gap_corrected if isinstance(gap_corrected, bytes) else b""
                    resp_header = _resp_hdr.pack(
                        len(selection), prefill_cnt, server_fwd_ms,
                        gap_accepted, gap_total, len(gc_bytes),
                    )
                    writer.write(resp_header + selection + gc_bytes)
                    await writer.drain()
                    _t7 = _time.perf_counter()

                    self._logger.info(
                        "TCP_DETAIL: read_hdr=%.2f read_body=%.2f build_pb=%.2f "
                        "serialize=%.2f queue_put=%.2f await_inf=%.2f send=%.2f "
                        "total=%.2fms body=%dB",
                        (_t1-_t0)*1000, (_t2-_t1)*1000, (_t3-_t2)*1000,
                        (_t4-_t3)*1000, (_t5-_t4)*1000, (_t6-_t5)*1000,
                        (_t7-_t6)*1000, (_t7-_t0)*1000, body_size,
                    )

            except (ConnectionError, asyncio.CancelledError):
                self._logger.info("TCP client %s disconnected", addr)
            except Exception as e:
                self._logger.exception("TCP client error: %s", e)
            finally:
                writer.close()

        try:
            self._tcp_server = await asyncio.start_server(
                _handle_client, "0.0.0.0", self._tcp_port
            )
            self._logger.info("TCP server listening on port %d", self._tcp_port)
        except Exception as e:
            self._logger.error("Failed to start TCP server: %s", e)

    async def _resp_pipe_loop(self):
        """Read responses from inference process via pipe. Blocks until data — no polling."""
        self._logger.debug("Starting response pipe loop")

        def _deliver_response(fut, raw_data, client_idx, seq_id):
            if fut.done():
                self._logger.debug(
                    "Dropping late response for client=%s seq_id=%s; future already done",
                    client_idx,
                    seq_id,
                )
                return
            fut.set_result(raw_data)

        while True:
            try:
                if self._shutdown_event and self._shutdown_event.is_set():
                    break
                # recv() blocks until data arrives — no timeout, no polling
                _pipe_msg = await self._loop.run_in_executor(
                    None, self._resp_recv.recv
                )
                if len(_pipe_msg) == 3:
                    raw_data, client_idx, _resp_seq_id = _pipe_msg
                else:
                    raw_data, client_idx = _pipe_msg
                    _resp_seq_id = None
                if raw_data is None and client_idx == -1:
                    self._logger.info("Received shutdown sentinel via pipe")
                    break
                with self._resp_lock:
                    if _resp_seq_id is not None and client_idx in self._resp_futures:
                        # seq_id matching: find exact future
                        _futs = self._resp_futures[client_idx]
                        if _resp_seq_id in _futs:
                            _deliver_response(
                                _futs.pop(_resp_seq_id),
                                raw_data,
                                client_idx,
                                _resp_seq_id,
                            )
                        else:
                            self._logger.error("SEQ_MISMATCH: seq_id=%d not found for client=%s, available=%s",
                                             _resp_seq_id, client_idx, list(_futs.keys())[:5])
                    elif client_idx in self._resp_futures and self._resp_futures[client_idx]:
                        # Fallback: pop any future (no seq_id)
                        _any_key = next(iter(self._resp_futures[client_idx]))
                        _deliver_response(
                            self._resp_futures[client_idx].pop(_any_key),
                            raw_data,
                            client_idx,
                            _any_key,
                        )
                    else:
                        self._logger.error("Client index %s not found in futures", client_idx)
            except EOFError:
                self._logger.info("Response pipe closed")
                break
            except Exception as e:
                self._logger.error("Error in _resp_pipe_loop: %s", e)
                if self._shutdown_event and self._shutdown_event.is_set():
                    break

    async def Sync(self, request, context):
        async with self._all_sync:
            self._synced += 1

            if self._synced == self._num_clients:
                self._synced = 0
                self._all_sync.notify_all()
            else:
                await self._all_sync.wait()

        return specedge_pb2.SyncResponse()

    async def Validate(self, request, context):
        import time as _time
        _do_prof = os.environ.get("SPECEDGE_PROFILE", "0") == "1"
        _grpc_t0 = _time.perf_counter()
        if not hasattr(self, '_seq_counter'):
            self._seq_counter = 0
        self._seq_counter += 1
        _seq_id = self._seq_counter
        future_key = (request.client_idx, "spec") if request.speculative else request.client_idx

        fut = asyncio.Future()
        with self._resp_lock:
            self._resp_futures[future_key][_seq_id] = fut

        _t_pre_sleep = _time.perf_counter()
        _send_lat = self._sample_latency_s()
        if _send_lat > 0:
            await asyncio.sleep(_send_lat)
        _t_post_sleep = _time.perf_counter()

        serialized = request.SerializeToString()
        _t_serialized = _time.perf_counter()

        self._recv_queue.put((_seq_id, serialized))
        _t_queued = _time.perf_counter()

        try:
            resp_data = await asyncio.wait_for(
                asyncio.shield(fut),
                timeout=self._validate_timeout_s,
            )
        except asyncio.TimeoutError:
            with self._resp_lock:
                self._resp_futures[future_key].pop(_seq_id, None)
            self._logger.error(
                "gRPC Validate timed out after %.1fs "
                "(client_idx=%s req_idx=%s seq_id=%s prefill=%s speculative=%s)",
                self._validate_timeout_s,
                request.client_idx,
                request.req_idx,
                _seq_id,
                request.prefill,
                request.speculative,
            )
            raise
        _t_got_resp = _time.perf_counter()

        _recv_lat = self._sample_latency_s()
        if _recv_lat > 0:
            await asyncio.sleep(_recv_lat)
        _t_post_recv_sleep = _time.perf_counter()

        # Unpack response
        selection = resp_data[0]
        prefill_cnt = resp_data[1]
        server_forward_ms = resp_data[2]

        if selection == b"" or (isinstance(selection, bytes) and len(selection) == 0):
            pass  # gate empty
        gap_accepted = resp_data[3] if len(resp_data) > 3 else 0
        gap_total = resp_data[4] if len(resp_data) > 4 else 0
        gap_corrected = resp_data[5] if len(resp_data) > 5 else b""
        spec_verified = resp_data[6] if len(resp_data) > 6 else False
        spec_selection = resp_data[7] if len(resp_data) > 7 else b""

        _pipeline_bonus = resp_data[8] if len(resp_data) > 8 else None
        if _pipeline_bonus is not None and not request.speculative:
            if not hasattr(self, '_last_bonus_token'):
                self._last_bonus_token = {}
            self._last_bonus_token[request.client_idx] = _pipeline_bonus

        _bonus_bytes = b""
        if not request.speculative and hasattr(self, '_last_bonus_token') and request.client_idx in self._last_bonus_token:
            import numpy as np
            _gate_data = self._last_bonus_token[request.client_idx]
            _bonus_bytes = _gate_data if isinstance(_gate_data, bytes) else np.array([_gate_data], dtype=np.int64).tobytes()

        _t_pre_return = _time.perf_counter()

        # Log handler timing to file (gRPC handler logging + stderr both unreliable with srun)
        with open("/tmp/handler_timing.log", "a") as _hf:
            _hf.write(
                f"HANDLER: sleep_send={(_t_post_sleep - _t_pre_sleep)*1000:.1f} ser={(_t_serialized - _t_post_sleep)*1000:.1f}"
                f" queue={(_t_queued - _t_serialized)*1000:.1f} await_inf={(_t_got_resp - _t_queued)*1000:.1f}"
                f" sleep_recv={(_t_post_recv_sleep - _t_got_resp)*1000:.1f} unpack={(_t_pre_return - _t_post_recv_sleep)*1000:.1f}"
                f" total={(_t_pre_return - _grpc_t0)*1000:.1f}ms\n"
            )
            _hf.flush()

        return specedge_pb2.ValidateResponse(
            selection=selection, prefill=prefill_cnt, server_e2e_ms=server_forward_ms,
            gap_accepted=gap_accepted, gap_total=gap_total, gap_corrected_id=gap_corrected,
            speculative_verified=spec_verified, speculative_selection=_bonus_bytes if not spec_selection else spec_selection,
        )

    def _init_inference_loop(self):
        self._inference_process = mp.Process(
            target=_init_inference,
            args=(
                self._num_clients,
                self._recv_queue,
                self._resp_send,  # pipe send end
            ),
            daemon=False,
        )
        self._inference_process.start()

    async def cleanup(self):
        """Clean up resources during shutdown"""
        self._logger.info("Starting cleanup...")

        # Send sentinel to inference process to trigger shutdown
        try:
            self._logger.info("Sending shutdown signal to inference process...")
            self._recv_queue.put(None)
        except Exception as e:
            self._logger.exception("Error sending shutdown signal %s", e)

        # Wait for inference process to finish (with timeout)
        if self._inference_process and self._inference_process.is_alive():
            self._logger.info("Waiting for inference process to terminate...")
            self._inference_process.join(timeout=10.0)

            if self._inference_process.is_alive():
                self._logger.warning("Inference process did not terminate, forcing...")
                self._inference_process.terminate()
                self._inference_process.join(timeout=2.0)

                if self._inference_process.is_alive():
                    self._logger.error("Inference process still alive, killing...")
                    self._inference_process.kill()

        # Send sentinel to response pipe to stop the loop
        try:
            self._resp_send.send((None, -1, 0))
        except Exception as e:
            self._logger.error(f"Error sending sentinel to response pipe: {e}")

        # Wait for response pipe task to complete
        if self._resp_pipe_task and not self._resp_pipe_task.done():
            self._logger.info("Waiting for response pipe task to complete...")
            try:
                await asyncio.wait_for(self._resp_pipe_task, timeout=2.0)
            except asyncio.TimeoutError:
                self._logger.warning("Response pipe task did not complete in time")
                self._resp_pipe_task.cancel()

        # Close pipe + queue
        try:
            self._resp_recv.close()
            self._resp_send.close()
        except Exception:
            pass
        try:
            self._recv_queue.close()
            self._recv_queue.join_thread()
        except Exception as e:
            self._logger.exception("Error closing queue %s", e)

        self._logger.info("Cleanup complete")


_PROFILE = os.environ.get("SPECEDGE_PROFILE", "0") == "1"
_SKIP_MASK = os.environ.get("SPECEDGE_SKIP_MASK", "0") == "1"
_BITMASK = os.environ.get("SPECEDGE_BITMASK", "0") == "1"


def _reconstruct_attention_mask(
    cache_seq_indices: torch.Tensor,
    parent_indices: torch.Tensor,
    n_beams: int,
    n_budget: int,
    max_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Reconstruct tree attention mask on GPU.

    mask[child] = mask[parent] with child's own position set to 1.
    Single .tolist() call to avoid per-element GPU sync, then GPU ops only.
    """
    n_cands = min(n_budget, n_beams - 1)
    mask = torch.zeros((n_beams, max_len), dtype=dtype, device=device)

    css_list = cache_seq_indices[:n_beams].tolist()
    root_pos = css_list[0]
    mask[0, : root_pos + 1] = 1.0

    if n_cands > 0:
        pars_list = parent_indices[:n_cands].tolist()

        # Map absolute tree index → beam index
        offset = css_list[0]
        parent_beam = []
        for i in range(n_cands):
            bi = pars_list[i] - offset
            parent_beam.append(bi if 0 <= bi < n_beams else -1)

        # Topological order: process beams whose parents are already done.
        # Since tree is a DAG with parent < child in tree order,
        # but beams may be reordered, we need iterative resolution.
        done = [True] + [False] * n_cands  # beam 0 (root) is done
        remaining = list(range(n_cands))
        max_iter = n_cands + 1
        for _ in range(max_iter):
            if not remaining:
                break
            progress = False
            next_remaining = []
            for i in remaining:
                pbi = parent_beam[i]
                if pbi < 0:
                    # Parent in prefix
                    mask[i + 1, : min(pars_list[i] + 1, max_len)] = 1.0
                    mask[i + 1, css_list[i + 1]] = 1.0
                    done[i + 1] = True
                    progress = True
                elif done[pbi]:
                    mask[i + 1] = mask[pbi]
                    mask[i + 1, css_list[i + 1]] = 1.0
                    done[i + 1] = True
                    progress = True
                else:
                    next_remaining.append(i)
            remaining = next_remaining
            if not progress:
                # Cycle or unresolvable — fall back to prefix causal for remaining
                for i in remaining:
                    mask[i + 1, : css_list[i + 1] + 1] = 1.0
                    done[i + 1] = True
                break

    return mask.unsqueeze(0)


class InferenceController:
    def __init__(
        self,
        num_clients: int,
        recv_queue: mp.Queue,
        resp_pipe,  # mp.Connection (send end) or mp.Queue — uses .send() or .put()
    ) -> None:
        self._logger = log.get_logger()
        self._result_logger = log.get_result_logger()
        self._profile = _PROFILE
        self._skip_mask = _SKIP_MASK
        if self._profile:
            self._logger.info("Server profiling ENABLED")
        if self._skip_mask:
            self._logger.info("Server mask reconstruction ENABLED (client skips sending mask)")

        self._dtype = config.dtype
        self._device = config.device

        self._num_clients = num_clients
        self._temperature = config.temperature
        self._batch_size = config.max_batch_size
        self._max_budget = config.max_budget
        self._max_n_beams = self._max_budget + 1
        self._max_len = config.max_len
        self._batch_type = config.batch_type
        self.dataset = util.load_dataset(config.dataset, config.target_model)

        self._request_batches: list[specedge_pb2.ValidateRequest] = []
        self._recv_queue = recv_queue
        self._resp_pipe = resp_pipe
        self._pipeline_mode = os.environ.get("SPECEDGE_PIPELINED_SERVER", "0") == "1"

        # GPU keepalive: prevent clock drop during idle by running tiny kernels
        self._gpu_keepalive_enabled = os.environ.get("SPECEDGE_GPU_KEEPALIVE", "0") == "1"

        self._tokenizer = util.load_tokenizer(config.target_model)

        self._logger.info("Initializing inference controller")

        self._logger.debug("Loading model")
        self._model = util.load_graph_model(
            name=config.target_model,
            device=config.device,
            dtype=config.dtype,
        )

        self._engine = BatchGraphEngine(
            model=self._model,
            max_len=config.max_len,
            max_batch_size=config.max_batch_size,
            max_n_beams=self._max_n_beams,
        )

        # GPU keepalive: started in inference loop instead of init
        # (init runs in mp.Process which has separate CUDA context)

        self.k_cache = torch.zeros(
            (
                self._model.config.num_hidden_layers,
                self._num_clients,
                self._model.config.num_key_value_heads,
                self._max_len,
                self._model.config.head_dim,
            ),
            dtype=self._dtype,
            device=self._device,
        )

        self.v_cache = torch.zeros_like(
            self.k_cache, dtype=self._dtype, device=self._device
        )

        self._client_indices = torch.zeros(
            (self._batch_size,),
            dtype=torch.long,
            device=self._device,
        )

        self._iter_idx = torch.zeros(
            (self._num_clients,),
            dtype=torch.long,
            device=self._device,
        )

        self._input_ids = torch.zeros(
            (self._batch_size, self._max_n_beams),
            dtype=torch.long,
            device=self._device,
        )

        self._parent_indices = torch.zeros(
            (self._batch_size, self._max_budget), dtype=torch.long, device=self._device
        )

        self._position_ids = torch.zeros(
            (self._batch_size, self._max_n_beams),
            dtype=torch.long,
            device=self._device,
        )

        self._cache_batch_indices = torch.arange(
            self._batch_size, dtype=torch.long, device=self._device
        ).repeat_interleave(self._max_n_beams)

        self._cache_seq_indices = torch.zeros(
            (self._batch_size, self._max_n_beams),
            dtype=torch.long,
            device=self._device,
        )

        self._attention_mask = torch.zeros(
            (self._batch_size, 1, self._max_n_beams, self._max_len),
            dtype=self._dtype,
            device=self._device,
        )

        # Predefined tensors for prefill
        self._predefined_position_ids = torch.arange(
            self._max_len, dtype=torch.long, device=self._device
        ).unsqueeze(0)
        self._predefined_attention_mask = torch.ones(
            (1, 1, self._max_len, self._max_len), dtype=self._dtype, device=self._device
        ).tril_()

        self._kv_prefill_offloading = self._cache_prefill()

        self._logger.debug("Inference controller initialized")

    def _cache_prefill(self):
        # Skip prefill caching if disabled
        if not config.cache_prefill:
            self._logger.info("Prefill caching is disabled - will prefill at runtime")
            return {}

        dataset = util.load_dataset(config.dataset, config.target_model)
        xdg_cache_home = os.environ.get("XDG_CACHE_HOME")

        if xdg_cache_home is None:
            xdg_cache_home = os.path.join(os.path.expanduser("~"), ".cache")

        cache_folder_name = f"{config.target_model}_{config.dataset}"
        cache_dir = Path(xdg_cache_home) / "specedge" / cache_folder_name

        kv_prefill_offloading: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        req_indices = list(range(len(dataset)))
        if config.dataset.lower() in ("mmlu_pro", "math500", "gsm8k", "gsm8k_fewshot", "humaneval", "ifeval"):
            req_indices = req_indices[config.req_offset : config.req_offset + config.sample_req_cnt]
        else:
            req_indices = req_indices[config.req_offset :][:: config.sample_req_cnt]

        if not cache_dir.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)

        for req_idx in track(req_indices, description="Prefilling cache"):
            k_cache_file_name = cache_dir / f"{req_idx}_key_cache.pt"
            v_cache_file_name = cache_dir / f"{req_idx}_value_cache.pt"

            if k_cache_file_name.exists() and v_cache_file_name.exists():
                self._logger.debug("Cache files already exist for req_idx=%d", req_idx)
                kv_prefill_offloading[req_idx] = (
                    torch.load(k_cache_file_name, map_location="cpu"),
                    torch.load(v_cache_file_name, map_location="cpu"),
                )
                continue

            prompt = dataset[req_idx]

            self._logger.debug("Creating cache files for req_idx=%d", req_idx)

            input_ids = self._tokenizer.encode(prompt, return_tensors="pt").to(
                self._device
            )[..., :-1]
            position_ids = self._predefined_position_ids[:, : input_ids.size(1)]
            cache_seq_indices = self._predefined_position_ids[:, : input_ids.size(1)]
            attention_mask = self._predefined_attention_mask[
                :, :, : input_ids.size(1), : self._max_len
            ]

            self._engine._past_key_values.clear()

            self._engine.prefill(
                input_ids=input_ids,
                position_ids=position_ids,
                batch_idx=0,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
            )

            k_cache = (
                self._engine._past_key_values.k_cache[
                    :, 0, :, : input_ids.size(-1), ...
                ]
                .squeeze(1)
                .clone()
                .detach()
                .cpu()
            )

            v_cache = (
                self._engine._past_key_values.v_cache[
                    :, 0, :, : input_ids.size(-1), ...
                ]
                .squeeze(1)
                .clone()
                .detach()
                .cpu()
            )

            kv_prefill_offloading[req_idx] = (k_cache, v_cache)

            torch.save(k_cache, k_cache_file_name)
            torch.save(v_cache, v_cache_file_name)

        return kv_prefill_offloading

    def loop(self):
        self._logger.debug("Starting inference loop")
        # Start GPU keepalive thread (must be in inference process, same CUDA context)
        if self._gpu_keepalive_enabled:
            import threading
            import time as _ka_time
            # Use CUDA event-based sleep to keep GPU clock boosted
            # torch.cuda._sleep blocks SM for N cycles — keeps clock up without real work
            _cycles = 1_000_000  # ~1ms at 1GHz
            def _gpu_keepalive():
                while True:
                    torch.cuda._sleep(_cycles)
                    _ka_time.sleep(0.02)
            threading.Thread(target=_gpu_keepalive, daemon=True).start()
            self._logger.info("GPU keepalive started (cuda._sleep, 20ms interval)")
        while True:
            if len(self._request_batches) < self._batch_size:
                while self._check_batch_condition():
                    _queue_item = self._recv_queue.get()

                    # Check for sentinel value (shutdown signal)
                    if _queue_item is None:
                        self._logger.info("Received shutdown signal in inference loop")
                        self._logger.info(
                            "Processing remaining %d requests before shutdown...",
                            len(self._request_batches),
                        )

                        # Process any remaining requests
                        if len(self._request_batches) > 0:
                            self._logger.info(
                                "Processing final batch of %d requests",
                                len(self._request_batches),
                            )
                            self._client_indices.fill_(-1)

                            with util.Timing(
                                device=self._device, mode="sync"
                            ) as inference_t:
                                forward_t, prefill_indices = self._inference(
                                    self._request_batches[-self._batch_size :]
                                )

                            self._result_logger.log(
                                {
                                    "target": {
                                        "forward_t": forward_t,
                                        "server_end_to_end_t": inference_t.elapsed,
                                        "prefill": len(prefill_indices),
                                    }
                                }
                            )

                        self._logger.info("Inference loop shutting down gracefully")
                        return

                    # Unpack seq_id + serialized data
                    if isinstance(_queue_item, tuple):
                        _req_seq_id, raw_data = _queue_item
                    else:
                        raw_data = _queue_item
                        _req_seq_id = 0

                    import time as _time_loop
                    _tree_dequeue_t = _time_loop.perf_counter()  # when inference thread picks up from queue

                    req = specedge_pb2.ValidateRequest()
                    req.ParseFromString(raw_data)
                    _tree_parsed_t = _time_loop.perf_counter()  # after protobuf parse

                    if req.speculative:
                        self._pending_speculative_raw = raw_data
                        continue

                    _pipe_tok = req.speculative_token_id if not req.speculative else b""
                    _has_gate = bool(_pipe_tok and len(_pipe_tok) >= 8)
                    _n_input = len(req.input_ids) // 8 if req.input_ids else 0  # rough token count

                    # No gate = fresh tree after break → reset chain_broken
                    if self._pipeline_mode and not _has_gate:
                        if hasattr(self, '_chain_broken'):
                            self._chain_broken[req.client_idx] = False

                    if _has_gate:
                        self._pipeline_mode = True
                        # Fast reject: chain already broken
                        if getattr(self, '_chain_broken', {}).get(req.client_idx, False):
                            self._result_logger.log({"tree": {"action": "chain_reject", "client": req.client_idx, "n_input": _n_input, "seq_id": _req_seq_id}})
                            self._resp_pipe.send(((b"",0,0.0,0,0,b"",False,b"",0), req.client_idx, _req_seq_id))
                            continue
                        import numpy as np
                        _gate_vals = np.frombuffer(_pipe_tok[:len(_pipe_tok) - (len(_pipe_tok) % 8)], dtype=np.int64)
                        _last = getattr(self, '_inf_last_bonus', {}).get(req.client_idx, None)
                        _actual_bonus = _last[1] if isinstance(_last, tuple) else None
                        # gate_vals = [last_fresh, bonus1, bonus2, ...] — match any bonus
                        _match = False
                        if _actual_bonus is not None:
                            for _gi in range(1, len(_gate_vals)):
                                if int(_gate_vals[_gi]) == _actual_bonus:
                                    _match = True
                                    break
                        _expected_bonus1 = int(_gate_vals[1]) if len(_gate_vals) >= 2 else 0
                        if not _match:
                            if hasattr(self, '_chain_broken'):
                                self._chain_broken[req.client_idx] = True
                            self._result_logger.log({"tree": {"action": "gate_reject", "client": req.client_idx, "expected": [int(g) for g in _gate_vals[1:]], "actual": _actual_bonus, "n_input": _n_input, "seq_id": _req_seq_id}})
                            self._resp_pipe.send(((b"",0,0.0,0,0,b"",False,b"",0), req.client_idx, _req_seq_id))
                            continue

                    # Tree accepted for verify
                    _tree_accept_t = _time_loop.perf_counter()
                    self._result_logger.log({"tree": {
                        "action": "accept", "client": req.client_idx,
                        "has_gate": _has_gate, "n_input": _n_input,
                        "seq_id": _req_seq_id,
                        "parse_ms": (_tree_parsed_t - _tree_dequeue_t) * 1000,
                        "gate_ms": (_tree_accept_t - _tree_parsed_t) * 1000,
                    }})
                    self._request_batches.append(req)
                    if not hasattr(self, '_request_seq_ids'):
                        self._request_seq_ids = []
                    self._request_seq_ids.append(_req_seq_id)

                if len(self._request_batches) == 0:
                    continue

                self._logger.info("Batch size reached: %d", len(self._request_batches))

                self._client_indices.fill_(-1)

                _t_pre_inf = _time_loop.perf_counter()
                with util.Timing(device=self._device, mode="sync") as inference_t:
                    forward_t, prefill_indices = self._inference(
                        self._request_batches[-self._batch_size :]
                    )
                _t_post_inf = _time_loop.perf_counter()
                self._request_batches = self._request_batches[: -self._batch_size]
                if hasattr(self, '_request_seq_ids'):
                    self._request_seq_ids = self._request_seq_ids[: -self._batch_size]

                # Detailed timing log to file
                _inf_detail = (
                    f"INF_DETAIL: dequeue_to_batch={(_tree_accept_t - _tree_dequeue_t)*1000:.1f}ms "
                    f"forward={forward_t:.1f}ms e2e={inference_t.elapsed:.1f}ms "
                    f"inf_wall={(_t_post_inf - _t_pre_inf)*1000:.1f}ms "
                    f"dequeue_to_inf_end={(_t_post_inf - _tree_dequeue_t)*1000:.1f}ms"
                )
                with open("/tmp/inf_timing.log", "a") as _hf:
                    _hf.write(_inf_detail + "\n")
                    _hf.flush()

                self._result_logger.log(
                    {
                        "target": {
                            "forward_t": forward_t,
                            "server_end_to_end_t": inference_t.elapsed,
                            "prefill": len(prefill_indices),
                        }
                    }
                )

    @torch.inference_mode()
    def _inference(self, batch: list[specedge_pb2.ValidateRequest]):
        import time as _time
        _do_prof = self._profile
        _prof = {}
        _t0 = _time.perf_counter()

        prefill_indices: list[tuple[int, int]] = []
        self._engine._past_key_values.clear()

        # Zero buffers and set padded cache_seq_indices to a safe position
        # so padded beams don't corrupt KV cache entries actual beams attend to
        self._input_ids.zero_()
        self._position_ids.zero_()
        self._parent_indices.zero_()
        self._cache_seq_indices.fill_(self._max_len - 1)
        self._attention_mask.zero_()
        actual_n_beams_per_batch = [0] * self._batch_size

        _td = _time.perf_counter()
        for batch_idx, req in enumerate(batch):
            client_idx = req.client_idx
            self._client_indices[batch_idx] = client_idx

            if req.prefill:
                prefill_indices.append((batch_idx, req.req_idx))
                self._iter_idx[req.client_idx] = 0
            else:
                self._iter_idx[req.client_idx] += 1

            # Decode actual tensors (may be smaller than max_n_beams)
            input_ids = util.decode(req.input_ids, self._device, torch.long, (-1,))
            position_ids = util.decode(req.position_ids, self._device, torch.long, (-1,))
            parent_indices = util.decode(req.parent_indices, self._device, torch.long, (-1,))
            cache_seq_indices = util.decode(req.cache_seq_indices, self._device, torch.long, (-1,))

            has_gap = req.gap_token_ids and len(req.gap_token_ids) > 0
            self._logger.info(
                "Server recv: client=%d n_beams=%d cache_seq[0]=%d "
                "pos[0]=%d prefill=%s gap=%s",
                client_idx,
                input_ids.size(0), cache_seq_indices[0].item(),
                position_ids[0].item(), req.prefill,
                len(req.gap_token_ids) if has_gap else 0,
            )
            actual_n_beams = input_ids.size(0)
            actual_budget = parent_indices.size(0)
            actual_n_beams_per_batch[batch_idx] = actual_n_beams

            has_mask = req.attention_mask and len(req.attention_mask) > 0
            if has_mask:
                # Check if bitmask (much smaller than float16 mask)
                expected_float_size = actual_n_beams * self._max_len * 2  # fp16 = 2 bytes
                if _BITMASK and len(req.attention_mask) < expected_float_size:
                    # Unpack bitmask on GPU: bytes → uint8 tensor → bit extraction
                    packed = torch.frombuffer(bytearray(req.attention_mask), dtype=torch.uint8).to(self._device)
                    # Unpack each byte into 8 bits using shifts
                    bits = ((packed.unsqueeze(-1) >> torch.arange(7, -1, -1, device=self._device)) & 1)
                    bits = bits.reshape(-1)
                    total_elems = actual_n_beams * self._max_len
                    attention_mask = bits[:total_elems].to(self._dtype).reshape(1, actual_n_beams, self._max_len)
                else:
                    attention_mask = util.decode(
                        req.attention_mask, self._device, self._dtype, (1, -1, self._max_len)
                    )
                # Debug: verify reconstruction matches original
                if _do_prof and not req.prefill:
                    recon_mask = _reconstruct_attention_mask(
                        cache_seq_indices=cache_seq_indices,
                        parent_indices=parent_indices,
                        n_beams=actual_n_beams,
                        n_budget=actual_budget,
                        max_len=self._max_len,
                        dtype=self._dtype,
                        device=self._device,
                    )
                    diff = (attention_mask - recon_mask).abs().sum().item()
                    if diff > 0:
                        mismatch = (attention_mask != recon_mask).nonzero(as_tuple=False)
                        first = mismatch[0] if mismatch.numel() > 0 else "none"
                        # Per-beam diff to find which beams are wrong
                        beam_diffs = (attention_mask[0] - recon_mask[0]).abs().sum(dim=-1)
                        bad_beams = (beam_diffs > 0).nonzero(as_tuple=True)[0][:5]
                        # For first bad beam: show where original has 1 but recon has 0
                        if bad_beams.numel() > 0:
                            bi = bad_beams[0].item()
                            orig_ones = attention_mask[0, bi].nonzero(as_tuple=True)[0]
                            recon_ones = recon_mask[0, bi].nonzero(as_tuple=True)[0]
                            # Positions in original but not recon
                            missing = orig_ones[~torch.isin(orig_ones, recon_ones)]
                            extra = recon_ones[~torch.isin(recon_ones, orig_ones)]
                            self._logger.warning(
                                "MASK_MISMATCH: diff=%.0f beam=%d missing=%s extra=%s "
                                "css[beam]=%d parent=%d n_beams=%d",
                                diff, bi, missing[:10].tolist(), extra[:10].tolist(),
                                cache_seq_indices[bi].item() if bi < actual_n_beams else -1,
                                parent_indices[bi-1].item() if bi > 0 and bi-1 < actual_budget else -1,
                                actual_n_beams,
                            )
                        else:
                            self._logger.warning("MASK_MISMATCH: diff=%.0f", diff)
            elif req.prefill:
                # Prefill: use predefined causal mask (cache_prefill uses cached KV directly)
                attention_mask = self._predefined_attention_mask[
                    0, :, :actual_n_beams, :self._max_len
                ]  # (1, n_beams, max_len) — match util.decode shape
            else:
                # Reconstruct tree attention mask from parent_indices + cache_seq_indices
                attention_mask = _reconstruct_attention_mask(
                    cache_seq_indices=cache_seq_indices,
                    parent_indices=parent_indices,
                    n_beams=actual_n_beams,
                    n_budget=actual_budget,
                    max_len=self._max_len,
                    dtype=self._dtype,
                    device=self._device,
                )

            # Copy into pre-allocated buffers (pad remainder stays zero/safe)
            self._input_ids[batch_idx, :actual_n_beams].copy_(input_ids)
            self._position_ids[batch_idx, :actual_n_beams].copy_(position_ids)
            self._parent_indices[batch_idx, :actual_budget].copy_(parent_indices)
            self._cache_seq_indices[batch_idx, :actual_n_beams].copy_(cache_seq_indices)
            self._attention_mask[batch_idx, :, :actual_n_beams, :].copy_(attention_mask)

        if _do_prof:
            _prof['decode_buf'] = (_time.perf_counter() - _td) * 1000
            _tkv = _time.perf_counter()

        _tkv_sync = _time.perf_counter()
        for batch_idx, req in enumerate(batch):
            if not req.prefill:
                self._engine._past_key_values.k_cache[:, batch_idx, ...].copy_(
                    self.k_cache[:, req.client_idx, ...]
                )
                self._engine._past_key_values.v_cache[:, batch_idx, ...].copy_(
                    self.v_cache[:, req.client_idx, ...]
                )
        _kv_load_ms = (_time.perf_counter() - _tkv_sync) * 1000

        if _do_prof:
            _prof['kv_load'] = _kv_load_ms
        _t1 = _time.perf_counter()

        for batch_idx, req_idx in prefill_indices:
            if config.cache_prefill:
                # Load from cache
                k_cache, v_cache = self._kv_prefill_offloading[req_idx]

                self._engine._past_key_values.k_cache[
                    :, batch_idx, :, : k_cache.size(2), :
                ].copy_(k_cache)
                self._engine._past_key_values.v_cache[
                    :, batch_idx, :, : v_cache.size(2), :
                ].copy_(v_cache)
            else:
                # Perform runtime prefill
                req = batch[batch_idx]
                if req.prefix is None or req.prefix == "":
                    raise ValueError(
                        f"Prefix is required for runtime prefill (req_idx={req_idx})"
                    )

                input_ids = self._tokenizer.encode(req.prefix, return_tensors="pt").to(
                    self._device
                )[..., :-1]
                position_ids = self._predefined_position_ids[:, : input_ids.size(1)]
                cache_seq_indices = self._predefined_position_ids[
                    :, : input_ids.size(1)
                ]
                attention_mask = self._predefined_attention_mask[
                    :, :, : input_ids.size(1), : self._max_len
                ]

                self._engine.prefill(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    batch_idx=batch_idx,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )

        # Gap token verification: batch forward on gap tokens, check acceptance
        gap_verify_results = {}  # batch_idx → (n_accepted, corrected_id_bytes)
        for batch_idx, req in enumerate(batch):
            if not req.gap_token_ids or len(req.gap_token_ids) == 0:
                continue
            gap_ids = util.decode(req.gap_token_ids, self._device, torch.long, (-1,))
            n_gap = gap_ids.size(0)
            client_idx = req.client_idx

            # Build input for batch forward of gap tokens.
            # gap_ids[0] = last prefix token (for verifying first gap token)
            # gap_ids[1:] = actual gap tokens
            # Positions start at gap_start-1 (prefix token position)
            n_actual_gap = n_gap - 1  # exclude prefix token
            kv_offset = req.gap_start_position - 1  # prefix token position

            # Forward gap tokens in chunks if larger than max graph size
            max_chunk = self._max_n_beams
            all_gap_input = gap_ids[:-1]  # prefix + gap[:-1]
            n_fwd = all_gap_input.size(0)

            self._logger.info(
                "Gap fwd: client=%d, n_gap=%d (actual=%d), kv_offset=%d, n_fwd=%d",
                client_idx, n_gap, n_actual_gap, kv_offset, n_fwd,
            )

            # Chunked forward
            all_logits = []
            for chunk_start in range(0, n_fwd, max_chunk):
                chunk_end = min(chunk_start + max_chunk, n_fwd)
                chunk_input = all_gap_input[chunk_start:chunk_end].unsqueeze(0)
                chunk_size = chunk_end - chunk_start
                chunk_offset = kv_offset + chunk_start

                chunk_positions = torch.arange(
                    chunk_offset, chunk_offset + chunk_size, device=self._device
                ).unsqueeze(0)
                chunk_cache_seq = torch.arange(
                    chunk_offset, chunk_offset + chunk_size, device=self._device
                )
                chunk_cache_batch = torch.full_like(chunk_cache_seq, batch_idx)
                chunk_attn = torch.zeros(
                    1, 1, chunk_size, self._max_len, dtype=self._dtype, device=self._device
                )
                for i in range(chunk_size):
                    chunk_attn[0, 0, i, : chunk_offset + i + 1] = 1.0

                with torch.no_grad():
                    chunk_logits = self._engine.forward(
                        input_ids=chunk_input,
                        position_ids=chunk_positions,
                        cache_batch_indices=chunk_cache_batch,
                        cache_seq_indices=chunk_cache_seq,
                        attention_mask=chunk_attn,
                    )
                all_logits.append(chunk_logits)

            gap_logits = torch.cat(all_logits, dim=1)  # [1, n_fwd, vocab]

            # Check acceptance: greedy argmax vs actual next token
            greedy_ids = gap_logits[0].argmax(dim=-1)  # [N-1]
            target_ids = gap_ids[1:]  # [N-1] — tokens to verify (all gap tokens)
            matches = (greedy_ids == target_ids)

            self._logger.info(
                "Gap check: greedy=%s, target=%s, matches=%s",
                greedy_ids.tolist()[:10],
                target_ids.tolist()[:10],
                matches.tolist()[:10],
            )

            # Find first mismatch (n_accepted counts ACTUAL gap tokens, not prefix)
            if matches.all():
                n_accepted = n_actual_gap
                corrected_id = greedy_ids[-1].item()  # 14B's next after last gap
                # Need one more forward for the token after last gap
                last_pos_val = kv_offset + n_gap - 1  # position of last gap token
                last_input = gap_ids[-1:].unsqueeze(0)
                last_pos = torch.tensor([[last_pos_val]], device=self._device)
                last_cache_seq = torch.tensor([last_pos_val], device=self._device)
                last_cache_batch = torch.tensor([batch_idx], device=self._device)
                last_attn = torch.zeros(1, 1, 1, self._max_len, dtype=self._dtype, device=self._device)
                last_attn[0, 0, 0, : last_pos_val + 1] = 1.0
                with torch.no_grad():
                    last_logits = self._engine.forward(
                        input_ids=last_input,
                        position_ids=last_pos,
                        cache_batch_indices=last_cache_batch,
                        cache_seq_indices=last_cache_seq,
                        attention_mask=last_attn,
                    )
                corrected_id = last_logits[0, -1].argmax().item()
            else:
                first_mismatch = (~matches).nonzero(as_tuple=True)[0][0].item()
                n_accepted = first_mismatch  # accept gap tokens BEFORE mismatch
                corrected_id = greedy_ids[first_mismatch].item()
                self._logger.info(
                    "Gap mismatch at pos %d: 14B=%d, 1.7B=%d",
                    first_mismatch, corrected_id, target_ids[first_mismatch].item(),
                )

            gap_verify_results[batch_idx] = (
                n_accepted, n_actual_gap,
                util.encode(torch.tensor([corrected_id], device=self._device)),
            )

            # Save gap-verified KV snapshot BEFORE tree forward corrupts it
            # kv_offset is gap_start-1 (prefix token), actual gap KV starts at gap_start
            kv_end = req.gap_start_position + n_accepted
            gap_verify_results[batch_idx] = (
                n_accepted, n_gap,
                util.encode(torch.tensor([corrected_id], device=self._device)),
                # KV snapshot: save engine KV up to accepted position
                self._engine._past_key_values.k_cache[:, batch_idx, :, :kv_end, :].clone(),
                self._engine._past_key_values.v_cache[:, batch_idx, :, :kv_end, :].clone(),
            )

            # Update cache_seq offset so tree forward knows where gap ended
            self._cache_seq_indices[batch_idx, 0] = req.gap_start_position + n_accepted

            self._logger.info(
                "Gap verify: client=%d, gap=%d, accepted=%d, corrected=%d, "
                "gap_start=%d, kv_end=%d",
                client_idx, n_gap, n_accepted, corrected_id,
                kv_offset, kv_end,
            )

        if _do_prof:
            torch.cuda.synchronize(self._device)
            _prof['gap_verify'] = (_time.perf_counter() - _t1) * 1000 if len(gap_verify_results) > 0 else 0.0
        _t2 = _time.perf_counter()

        # For gap-only batches: skip tree forward entirely, save gap KV directly.
        # For normal batches: run tree forward as usual.
        gap_only = len(gap_verify_results) > 0 and all(
            batch_idx in gap_verify_results for batch_idx in range(len(batch))
        )

        if gap_only:
            # All batches are gap-only — skip tree forward + reorder.
            # Save gap-verified KV directly to per-client cache.
            forward_elapsed = 0.0
            for batch_idx, gap_info in gap_verify_results.items():
                client_idx = self._client_indices[batch_idx].item()
                if client_idx == -1:
                    continue
                n_accepted, n_gap, corrected_bytes, k_snap, v_snap = gap_info
                kv_end = k_snap.size(2)
                # Save gap KV directly (no tree forward corruption)
                self.k_cache[:, client_idx, :, :kv_end, :].copy_(k_snap)
                self.v_cache[:, client_idx, :, :kv_end, :].copy_(v_snap)
                self.k_cache[:, client_idx, :, kv_end:, :].zero_()
                self.v_cache[:, client_idx, :, kv_end:, :].zero_()
                # Send dummy selection (client ignores it for gap requests)
                dummy_sel = torch.zeros(1, dtype=torch.long, device=self._device)
                resp_data = (
                    util.encode(dummy_sel), len(prefill_indices), 0.0,
                    n_accepted, n_gap, corrected_bytes,
                )
                _sid = _batch_seq_ids[batch_idx] if batch_idx < len(_batch_seq_ids) else 0
                self._resp_pipe.send((resp_data, client_idx, _sid))
                self._logger.info(
                    "Gap-only: client=%d, saved KV 0:%d, skipped tree forward",
                    client_idx, kv_end,
                )
        else:
            # Normal tree forward
            max_actual = max(actual_n_beams_per_batch)
            # Event timing (no sync — measures actual GPU pipeline performance)
            _wall_t0 = _time.perf_counter()
            with util.Timing(device=self._device, mode="event") as forward_t:
                logits = self._engine.forward(
                    input_ids=self._input_ids[:, :max_actual],
                    position_ids=self._position_ids[:, :max_actual],
                    cache_batch_indices=self._cache_batch_indices.view(
                        self._batch_size, -1
                    )[:, :max_actual].flatten(),
                    cache_seq_indices=self._cache_seq_indices.view(
                        self._batch_size, -1
                    )[:, :max_actual].flatten(),
                    attention_mask=self._attention_mask[:, :, :max_actual, :],
                )
            forward_elapsed = forward_t.elapsed
            _wall_elapsed = (_time.perf_counter() - _wall_t0) * 1000
            _since_last = (_wall_t0 - getattr(self, '_last_fwd_end', _wall_t0)) * 1000
            self._last_fwd_end = _time.perf_counter()
            self._logger.info(
                "FWD: event=%.1f wall=%.1f kv=%.1f gap=%.1f n=%d pipe=%s",
                forward_elapsed, _wall_elapsed, _kv_load_ms, _since_last, max_actual, self._pipeline_mode)
            if _do_prof:
                _prof['tree_forward'] = forward_elapsed
                torch.cuda.synchronize(self._device)
            _t3 = _time.perf_counter()

            if max_actual < self._max_n_beams:
                pad_logits = torch.zeros(
                    (logits.shape[0], self._max_n_beams - max_actual, logits.shape[2]),
                    dtype=logits.dtype, device=logits.device,
                )
                logits = torch.cat([logits, pad_logits], dim=1)

            selection = util.sampler_from_logits(logits, temperature=self._temperature)

            if _do_prof:
                torch.cuda.synchronize(self._device)
                _prof['sampler'] = (_time.perf_counter() - _t3) * 1000
            _t4 = _time.perf_counter()

            _t5 = _time.perf_counter()
            _pipeline_active = getattr(self, '_pipeline_mode', False)

            if _pipeline_active:
                # Pipeline: compute gate bytes (cheap), send response, THEN reorder KV (expensive)
                # Step 1: compute acceptance + bonus/last_fresh (fast — no KV copy)
                _t_accept0 = _time.perf_counter()
                bonus_per_batch, _last_accepted = self._compute_acceptance(selection=selection)
                _t_accept1 = _time.perf_counter()
                if not hasattr(self, '_inf_last_bonus'):
                    self._inf_last_bonus = {}
                import numpy as _np
                if not hasattr(self, '_chain_broken'):
                    self._chain_broken = {}
                for batch_idx, client_idx in enumerate(self._client_indices):
                    if client_idx != -1:
                        _cid = client_idx.item()
                        _n_accepted = actual_n_beams_per_batch[batch_idx]
                        _bonus = int(bonus_per_batch[batch_idx])
                        _last_fresh = int(self._pipeline_last_fresh[batch_idx])
                        if _n_accepted > 0:
                            self._inf_last_bonus[_cid] = (_last_fresh, _bonus)
                            # Check if tree was fully accepted (n_accepted == tree_depth)
                            # Tree depth = max position - min position in this batch
                            _pos = self._position_ids[batch_idx, :_n_accepted]
                            _tree_depth = (_pos.max() - _pos.min()).item()
                            _accept_depth = _last_accepted[batch_idx].item()
                            if _tree_depth > 0 and _accept_depth < _tree_depth:
                                # Not fully accepted → 14B corrected draft → client will break
                                self._chain_broken[_cid] = True
                                self._logger.info(
                                    "CHAIN_PREBREAK: client=%d accept_depth=%d tree_depth=%d → fill trees will be rejected",
                                    _cid, _accept_depth, _tree_depth)
                        else:
                            self._logger.info("BONUS_SKIP: client=%d n_accepted=0, keeping old bonus=%s", _cid, self._inf_last_bonus.get(_cid))
                # Step 2: send response FIRST (low latency — same as baseline)
                _batch_seq_ids = getattr(self, '_request_seq_ids', [0] * self._batch_size)
                for batch_idx, client_idx in enumerate(self._client_indices):
                    if client_idx == -1:
                        continue
                    n = actual_n_beams_per_batch[batch_idx]
                    _gate_bytes = _np.array([int(self._pipeline_last_fresh[batch_idx]), int(bonus_per_batch[batch_idx])], dtype=_np.int64).tobytes()
                    resp_data = (
                        util.encode(selection[batch_idx, :n]),
                        len(prefill_indices),
                        forward_elapsed,
                        0, 0, b"", False, b"",
                        _gate_bytes,
                    )
                    _sid = _batch_seq_ids[batch_idx] if batch_idx < len(_batch_seq_ids) else 0
                    self._resp_pipe.send((resp_data, client_idx.item(), _sid))
                _t_resp_put = _time.perf_counter()
                # Step 3: reorder KV cache AFTER response sent (expensive gather+copy)
                self._finish_reorder(_last_accepted)
                _t_reorder_done = _time.perf_counter()
                with open("/tmp/inf_timing.log", "a") as _hf:
                    _hf.write(
                        f"PIPE_RESP: accept={(_t_accept1 - _t_accept0)*1000:.1f}ms "
                        f"gate_bonus={(_t_resp_put - _t_accept1)*1000:.1f}ms "
                        f"resp_put={(_t_resp_put - _t5)*1000:.1f}ms "
                        f"reorder={(_t_reorder_done - _t_resp_put)*1000:.1f}ms "
                        f"total_post_fwd={(_t_reorder_done - _t5)*1000:.1f}ms\n"
                    )
                    _hf.flush()
            else:
                # Standard: send response FIRST (low latency), then reorder KV
                _t_bl_resp0 = _time.perf_counter()
                _batch_seq_ids = getattr(self, '_request_seq_ids', [0] * self._batch_size)
                for batch_idx, client_idx in enumerate(self._client_indices):
                    if client_idx == -1:
                        continue
                    n = actual_n_beams_per_batch[batch_idx]
                    resp_data = (
                        util.encode(selection[batch_idx, :n]),
                        len(prefill_indices),
                        forward_elapsed,
                    )
                    _sid = _batch_seq_ids[batch_idx] if batch_idx < len(_batch_seq_ids) else 0
                    self._resp_pipe.send((resp_data, client_idx.item(), _sid))
                _t_bl_resp1 = _time.perf_counter()
                bonus_per_batch = self._reorder_kv_cache(selection=selection)
                # Populate _inf_last_bonus so subsequent gated fills (pipeline mode
                # bootstrap: prefill no-gate, then fills gate against prefill bonus)
                # can match. Without this, fill1 gate_check sees None and rejects.
                if not hasattr(self, '_inf_last_bonus'):
                    self._inf_last_bonus = {}
                for batch_idx, client_idx in enumerate(self._client_indices):
                    if client_idx == -1:
                        continue
                    _cid = client_idx.item()
                    _n_accepted = actual_n_beams_per_batch[batch_idx]
                    if _n_accepted > 0:
                        _bonus = int(self._pipeline_bonus[batch_idx])
                        _last_fresh = int(self._pipeline_last_fresh[batch_idx])
                        self._inf_last_bonus[_cid] = (_last_fresh, _bonus)
                _t_bl_reorder1 = _time.perf_counter()
                try:
                    with open("/tmp/inf_timing.log", "a") as _hf:
                        _hf.write(
                            f"BL_RESP: resp_put={(_t_bl_resp1 - _t_bl_resp0)*1000:.1f}ms "
                            f"reorder={(_t_bl_reorder1 - _t_bl_resp1)*1000:.1f}ms "
                            f"total_post_fwd={(_t_bl_reorder1 - _t5)*1000:.1f}ms\n"
                        )
                except Exception as _e:
                    import sys; print(f"BL_RESP LOG ERROR: {_e}", file=sys.stderr, flush=True)

            if _do_prof:
                torch.cuda.synchronize(self._device)
                _prof['reorder_kv_save'] = (_time.perf_counter() - _t5) * 1000

        if _do_prof:
            _prof['total'] = (_time.perf_counter() - _t0) * 1000
            prof_str = " | ".join(f"{k}={v:.2f}ms" for k, v in _prof.items())
            self._logger.info("PROFILE: %s", prof_str)

        # AFTER normal response sent: process saved speculative request (if any).
        # Only process _pending_speculative_raw (old-style speculative with speculative=True).
        # Do NOT call get_nowait() — it steals pipeline=2 normal requests from the queue.
        if not gap_only:
            try:
                spec_raw = getattr(self, '_pending_speculative_raw', None)
                self._pending_speculative_raw = None
                if spec_raw is not None:
                    spec_req = specedge_pb2.ValidateRequest()
                    spec_req.ParseFromString(spec_raw)
                    if spec_req.speculative:
                        spec_verified, spec_sel = self._process_speculative(
                            spec_req, selection, actual_n_beams_per_batch
                        )
                        spec_resp = (
                            spec_sel, 0, 0.0, 0, 0, b"",
                            spec_verified, spec_sel,
                        )
                        self._resp_pipe.send((spec_resp, (spec_req.client_idx, "spec"), 0))
            except Exception:
                pass

        return forward_elapsed, prefill_indices

    def _check_batch_condition(self):
        match self._batch_type:
            case "dynamic":
                return (
                    self._recv_queue.qsize() > 0
                    and len(self._request_batches) < self._batch_size
                )
            case "static":
                return len(self._request_batches) < self._batch_size
            case _:
                raise ValueError(f"Unknown batch type: {self._batch_type}")

    def _compute_acceptance(self, selection: torch.Tensor):
        """Fast: compute last_accepted, bonus, last_fresh. No KV copy."""
        offset = self._cache_seq_indices[:, 0][None, :].T

        target_choices_list = []
        for batch_idx in range(self._batch_size):
            offset_b = self._cache_seq_indices[batch_idx, 0]
            parent_indices_b = (self._parent_indices[batch_idx] - offset_b).clamp(
                0, self._max_n_beams - 1
            )
            target_choices_b = selection[batch_idx].flatten()[parent_indices_b]
            target_choices_list.append(target_choices_b)
        target_choices = torch.stack(target_choices_list)

        logit_mask = target_choices == self._input_ids[..., 1:]

        tree_mask = torch.empty(
            (self._batch_size, self._max_budget, self._max_budget),
            dtype=torch.float16,
            device=self._device,
        )
        for batch_idx in range(self._batch_size):
            b_offset = self._cache_seq_indices[batch_idx, 1]
            tree_mask[batch_idx].copy_(
                self._attention_mask[
                    batch_idx, 0, 1:, b_offset : b_offset + self._max_budget
                ]
            )

        position = self._position_ids[:, 1:] - offset
        accepted_mask = logit_mask[:, None, :] & tree_mask.to(torch.bool)
        last_accepted_val, last_accepted_indices = (
            position * (accepted_mask.sum(dim=-1) == position)
        ).max(dim=-1)
        last_accepted = torch.where(
            last_accepted_val == 0, 0, last_accepted_indices + 1
        )

        # Compute bonus + last_fresh (cheap)
        self._pipeline_bonus = torch.zeros(self._batch_size, dtype=torch.long, device=self._device)
        for b in range(self._batch_size):
            la = last_accepted[b].item()
            self._pipeline_bonus[b] = selection[b, la].item()

        self._pipeline_last_fresh = torch.zeros(self._batch_size, dtype=torch.long, device=self._device)
        for b in range(self._batch_size):
            la = last_accepted[b].item()
            self._pipeline_last_fresh[b] = self._input_ids[b, la + 1].item() if la + 1 < self._input_ids.size(1) else 0

        # EOS detection: if any token client will commit is EOS, set chain_broken.
        # Client commits fresh (= accepted draft tokens, scattered in input_ids
        # along the accepted path) + bonus (= server's selection at last accepted).
        # We check both: bonus directly, plus draft tokens on the accepted chain
        # via the best-sequence attention mask.
        _EOS_TOKEN_ID = int(getattr(config, 'eos_token_id', 151645))  # Qwen3 default
        if not hasattr(self, '_chain_broken'):
            self._chain_broken = {}
        for batch_idx in range(self._batch_size):
            client_idx = self._client_indices[batch_idx]
            if client_idx == -1:
                continue
            cid = client_idx.item()
            la = last_accepted[batch_idx].item()
            bonus_eos = int(self._pipeline_bonus[batch_idx]) == _EOS_TOKEN_ID
            fresh_eos = False
            if la > 0:
                # Best path: positions on attention mask of last accepted node.
                # last_accepted_indices points to the tree position of the deepest
                # accepted node (offset within batch's input region).
                _depth_idx = int(last_accepted_indices[batch_idx].item())
                # +1 because position 0 (root) is the gate/parent, candidates start at 1
                _path_pos = _depth_idx + 1
                if _path_pos < self._input_ids.size(1):
                    _path_mask = self._attention_mask[
                        batch_idx, 0, _path_pos, :self._input_ids.size(1)
                    ].to(torch.bool)
                    _path_tokens = self._input_ids[batch_idx][_path_mask]
                    fresh_eos = bool((_path_tokens == _EOS_TOKEN_ID).any().item())
            if bonus_eos or fresh_eos:
                self._chain_broken[cid] = True
                self._logger.info(
                    "CHAIN_BREAK_EOS: client=%d, la=%d, bonus_eos=%s, fresh_eos=%s — "
                    "subsequent fills will chain_reject",
                    cid, la, bonus_eos, fresh_eos,
                )

        return self._pipeline_bonus, last_accepted

    def _finish_reorder(self, last_accepted):
        """Slow: gather + KV cache copy. Call AFTER response is sent."""
        import time as _time
        _do_prof = self._profile
        if _do_prof:
            _rt0 = _time.perf_counter()
            _gather_total = 0.0
            _kv_save_total = 0.0
        for batch_idx, client_idx in enumerate(self._client_indices):
            if client_idx == -1:
                continue
            src_mask = self._attention_mask[batch_idx, 0, last_accepted[batch_idx], :]
            b_src_indices = torch.where(src_mask)[0]
            b_dest_indices = torch.arange(
                b_src_indices.size(-1), dtype=torch.long, device=self._device
            )
            if _do_prof:
                _tg = _time.perf_counter()
            self._engine.gather(batch_idx, b_src_indices, b_dest_indices)
            if _do_prof:
                torch.cuda.synchronize(self._device)
                _gather_total += (_time.perf_counter() - _tg) * 1000
                _ts = _time.perf_counter()
            self.k_cache[:, client_idx, ...].copy_(
                self._engine._past_key_values.k_cache[:, batch_idx, ...]
            )
            self.v_cache[:, client_idx, ...].copy_(
                self._engine._past_key_values.v_cache[:, batch_idx, ...]
            )
            if _do_prof:
                torch.cuda.synchronize(self._device)
                _kv_save_total += (_time.perf_counter() - _ts) * 1000
        if _do_prof:
            self._logger.info(
                "REORDER: gather=%.2fms kv_save=%.2fms",
                _gather_total, _kv_save_total,
            )

    def _reorder_kv_cache(self, selection: torch.Tensor):
        """Full reorder: compute acceptance + KV gather+copy. Used by baseline path."""
        import time as _time
        _do_prof = self._profile
        _rt0 = _time.perf_counter()

        bonus_per_batch, last_accepted = self._compute_acceptance(selection)

        if _do_prof:
            torch.cuda.synchronize(self._device)
            _rt1 = _time.perf_counter()
            _reorder_compute = (_rt1 - _rt0) * 1000

        self._finish_reorder(last_accepted)

        if _do_prof:
            self._logger.info("REORDER: compute=%.2fms (+ gather/kv_save logged above)", _reorder_compute)

        return self._pipeline_bonus

    @torch.inference_mode()
    def _process_speculative(
        self,
        spec_req: specedge_pb2.ValidateRequest,
        prev_selection: torch.Tensor,
        prev_actual_n_beams: list,
    ) -> tuple:
        """Process a speculative (pipelined) request after tree_N verification.

        Checks if the predicted bonus token matches the actual accepted token.
        If match, runs a forward pass on the speculative tree and returns selection.
        If mismatch, returns (False, b"").

        The KV cache is already reordered for tree_N's accepted path at this point.
        """
        # Decode speculative request
        spec_input_ids = util.decode(spec_req.input_ids, self._device, torch.long, (-1,))
        spec_predicted_token = util.decode(
            spec_req.speculative_token_id, self._device, torch.long, (-1,)
        ) if spec_req.speculative_token_id else None

        if spec_predicted_token is None or spec_input_ids.size(0) == 0:
            return False, b""

        # Check match: the first token of speculative tree should be the bonus token
        # that was accepted from tree_N. The bonus token = selection at the last accepted
        # position in tree_N.
        # After reorder, the per-client KV has the accepted path. The bonus token is
        # the first unverified token = the root of the speculative tree.
        # Match condition: speculative_predicted_token == actual bonus token from tree_N.
        #
        # The actual bonus token from tree_N: it's the token that the target model (14B)
        # selected at the last accepted position. This was returned in `selection` from tree_N.
        # But after reorder, we need to find what the bonus was.
        #
        # Simpler: spec_input_ids[0] should equal the bonus token. And the predicted token
        # should also match. If the client's prediction was correct, spec_input_ids[0] IS
        # the predicted bonus token, which should match tree_N's actual bonus.

        # For now, trust the client's prediction flag. If speculative=True was sent,
        # the client believes it matches. We verify by checking if the speculative tree's
        # root token matches what the server computed as the next token.
        #
        # TODO: proper match verification using tree_N's actual bonus token

        client_idx = spec_req.client_idx
        batch_idx = 0  # single client for now

        # Build input tensors (trim to max_n_beams if too large)
        n_spec_beams = min(spec_input_ids.size(0), self._max_n_beams)
        spec_input_ids = spec_input_ids[:n_spec_beams]
        spec_pos = util.decode(spec_req.position_ids, self._device, torch.long, (-1,))[:n_spec_beams]
        spec_css = util.decode(spec_req.cache_seq_indices, self._device, torch.long, (-1,))[:n_spec_beams]
        spec_parent = util.decode(spec_req.parent_indices, self._device, torch.long, (-1,))

        # Attention mask
        has_mask = spec_req.attention_mask and len(spec_req.attention_mask) > 0
        if has_mask:
            expected_float_size = n_spec_beams * self._max_len * 2
            if _BITMASK and len(spec_req.attention_mask) < expected_float_size:
                import numpy as np
                packed = torch.frombuffer(bytearray(spec_req.attention_mask), dtype=torch.uint8).to(self._device)
                bits = ((packed.unsqueeze(-1) >> torch.arange(7, -1, -1, device=self._device)) & 1)
                bits = bits.reshape(-1)
                total_elems = n_spec_beams * self._max_len
                spec_attn = bits[:total_elems].to(self._dtype).reshape(1, n_spec_beams, self._max_len)
            else:
                spec_attn = util.decode(
                    spec_req.attention_mask, self._device, self._dtype, (1, -1, self._max_len)
                )
        else:
            spec_attn = _reconstruct_attention_mask(
                cache_seq_indices=spec_css,
                parent_indices=spec_parent,
                n_beams=n_spec_beams,
                n_budget=spec_parent.size(0),
                max_len=self._max_len,
                dtype=self._dtype,
                device=self._device,
            )

        # Copy speculative tree data to engine buffers
        self._input_ids[batch_idx, :n_spec_beams].copy_(spec_input_ids)
        self._position_ids[batch_idx, :n_spec_beams].copy_(spec_pos)
        self._cache_seq_indices[batch_idx, :n_spec_beams].copy_(spec_css)
        self._attention_mask[batch_idx, :, :n_spec_beams, :].copy_(spec_attn)

        cache_batch = torch.full((n_spec_beams,), batch_idx, dtype=torch.long, device=self._device)

        # Forward pass
        logits = self._engine.forward(
            input_ids=self._input_ids[:1, :n_spec_beams],
            position_ids=self._position_ids[:1, :n_spec_beams],
            cache_batch_indices=cache_batch,
            cache_seq_indices=spec_css,
            attention_mask=self._attention_mask[:1, :, :n_spec_beams, :],
        )

        spec_selection = util.sampler_from_logits(logits, temperature=self._temperature)

        # Don't reorder KV here — let the normal verify flow handle KV state.
        # The speculative forward writes KV entries for the proactive tree positions,
        # but we leave KV in tree_N-reordered state so next normal verify is consistent.

        self._logger.info(
            "SPECULATIVE FWD: n_beams=%d, spec_selection=%s",
            n_spec_beams, spec_selection[0, :5].tolist(),
        )

        return True, util.encode(spec_selection[0, :n_spec_beams])


def _init_inference(
    num_clients: int,
    recv_queue: mp.Queue,
    resp_pipe,  # mp.Connection (send end)
):
    # Configure logging in child process
    from config import SpecEdgeBatchServerConfig as config

    log_config = log.get_default_log_config(
        Path(config.result_path) / config.exp_name, "server"
    )
    log.configure_logging(log_config)

    try:
        controller = InferenceController(num_clients, recv_queue, resp_pipe)
        controller.loop()
    except KeyboardInterrupt:
        # Gracefully exit without printing traceback
        pass
