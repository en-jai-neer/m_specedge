import asyncio
import os
from typing import Optional

import numpy as np
import torch

import log
import util
from config import SpecEdgeClientConfig as config
from specedge.client.proactive import SpecExecProactiveDraft
from specedge.network.grpc import GrpcClientController
from specedge.network.tcp import TcpClientController
from specedge.tree import Tree


class SpecExecClient:
    # Class-level EMA state — persists across queries (new instance per query)
    _shared_ema_server_rtt = None
    _shared_ema_forward_cost = None
    _shared_ema_client_wait = None  # EMA of actual client wait (send→recv), includes all latency
    _shared_proactive_time_budget = 20.0  # start small → measure RTT on first step
    _shared_network_overhead = 5.0  # default 5ms, updated when measurable
    _shared_ema_accept_rate = None
    _shared_ema_draft_time = None
    _shared_ema_edge_fwd_cost = None

    def __init__(
        self,
        engine,
        tokenizer,
        prompt: str,
        max_len: int,
    ) -> None:
        # logging
        self._logger = log.get_logger()
        self._result_logger = log.get_result_logger()
        self._verbose = os.environ.get("SPECEDGE_VERBOSE", "0") == "1"
        self._bonus_kv_ready = False

        self._logger.debug("Initializing SpecExecClient")

        self._optimization = config.optimization
        self._draft_forward_time_mode = (
            "no-sync" if self._optimization >= 2 else "event"
        )
        self._target_time_mode = "no-sync" if self._optimization >= 2 else "sync"

        self._device = config.device
        self._dtype = config.compute_dtype 

        self._max_n_beams = config.max_n_beams
        self._max_beam_len = config.max_beam_len
        self._max_branch_width = config.max_branch_width
        self._max_budget = config.max_budget

        self._proactive_type = config.proactive_type

        self._max_new_tokens = config.max_new_tokens
        self._client_idx = config.client_idx

        self._verify_configs()

        self._engine = engine
        self._tokenizer = tokenizer
        self._engine.reset()

        self._prompt = prompt
        self._prefix_tokens = self._tokenizer.encode(prompt, return_tensors="pt").to(
            self._device
        )[: config.max_len]
        self._num_original_tokens = self._prefix_tokens.numel()
        self._max_len = max_len

        self._tree = Tree(
            prefix_tokens=self._prefix_tokens,
            device=self._device,
            dtype=self._dtype,
            max_len=self._engine.max_len,
        )
        _use_tcp = os.environ.get("SPECEDGE_USE_TCP", "0") == "1"
        if _use_tcp:
            self._validator = TcpClientController(
                host=config.host,
                device=self._device,
                additional_latency_ms=getattr(config, 'additional_latency_ms', 0),
            )
            self._logger.info("Using TCP transport (port %d)", self._validator._tcp_port)
        else:
            self._validator = GrpcClientController(
                host=config.host,
                device=self._device,
                additional_latency_ms=getattr(config, 'additional_latency_ms', 0),
            )

        self._proactive_client: Optional[SpecExecProactiveDraft] = None
        # Proactive/pipelined bookkeeping is read on the baseline path too.
        self._previous_proactive_draft = False
        self._proactive_draft = False
        self._last_proactive_depth_reduction = 0
        self._last_actual_proactive_depth = 0
        self._pending_speculative = None
        self._spec_callback_result = None
        self._pipelined_spec_verified = False
        self._pipelined_spec_selection = b""

        # Adaptive proactive sizing (EMA state shared across queries)
        self._adaptive_proactive = config.adaptive_proactive
        self._ema_alpha = 0.5
        self._safety_margin = 1.0

        if self._proactive_type != "disabled":
            self._proactive_client = SpecExecProactiveDraft(
                tree=self._tree,
                engine=self._engine,
                max_len=self._max_len,
            )

        # Phase switching (edge-only AR when confident)
        self._phase_switching = config.phase_switching
        self._phase_confidence_threshold = config.phase_confidence_threshold
        self._phase_min_tokens = config.phase_min_tokens
        self._in_edge_phase = False
        self._edge_phase_tokens = 0
        self._gap_token_ids = []  # tokens generated in edge phase (for server KV catch-up)
        self._last_confidence = 0.0  # confidence from previous step (no extra forward)
        self._last_draft_softmax = 0.0  # draft model's avg softmax top-1
        self._last_draft_entropy = 0.0
        self._last_draft_margin = 0.0
        self._last_draft_std = 0.0
        self._cumul_draft_softmax_sum = 0.0  # cumulative softmax sum across steps
        self._cumul_draft_softmax_cnt = 0    # cumulative step count
        self._phase_softmax_threshold = config.phase_softmax_threshold
        self._softmax_cumulative = config.softmax_cumulative

        # Dynamic offload
        self._dynamic_offload = config.dynamic_offload
        self._offload_threshold = config.offload_threshold

        # Phase A→B return (bidirectional switching)
        self._phase_allow_return = config.phase_allow_return
        self._phase_max_edge_tokens = config.phase_max_edge_tokens
        self._returning_from_edge = False
        self._pre_edge_prefix_len = 0
        self._pre_edge_prefix_tokens_len = 0

        # CARROT router state (used only when SPECEDGE_ROUTER_ENABLED=True;
        # always initialized so attributes exist on the instance).
        self._prefill_done = False
        self._prefill_logits = None
        self._prefill_elapsed = 0.0
        self._router_elapsed = None
        self._router_pure_elapsed = None
        self._router_score = None
        self._n_edge_only_tokens = 0

    def _verify_configs(self):
        if self._proactive_type not in ["included", "excluded", "disabled"]:
            raise ValueError(f"Invalid proactive_type: {self._proactive_type}")

    async def generate(self, req_idx: int):
        """
        Generate a sequence using SpecExec up to max_new_tokens.
        """

        self._logger.info("Generating sequence req_idx=%d", req_idx)

        util.set_seed(config.seed)
        step_idx = 0

        # Continuous async mode: fully pipelined draft+verify (handles its own prefill)
        _use_continuous_async = (
            os.environ.get("SPECEDGE_PIPELINED", "0") == "1"
        )
        if _use_continuous_async:
            self._logger.info("ASYNC: using continuous async draft loop (pipeline prefill)")
            # Reset proactive state — async loop doesn't use proactive
            if self._proactive_client is not None:
                self._proactive_draft = False
                self._previous_proactive_draft = False
            await self._generate_continuous_async(req_idx)
            # Finalize output
            self._logger.info("Finished generating sequence req_idx=%d", req_idx)
            generated_tokens = self._prefix_tokens[0, self._num_original_tokens:]
            generated_text = self._tokenizer.decode(
                generated_tokens, skip_special_tokens=True
            )
            self._logger.info("Generated sequence: \n%s", generated_text)
            req_summary = {
                "type": "request_summary",
                "client_idx": self._client_idx,
                "req_idx": req_idx,
                "total_steps": -1,
                "generated_text": generated_text,
                "switched_to_edge": False,
                "offload_mode": "async",
            }
            accuracy = util.score_benchmark_answer(req_idx, generated_text)
            if accuracy is not None:
                req_summary["accuracy"] = accuracy
            self._result_logger.log(req_summary)
            return

        # Baseline path: prefill via _cycle
        self._logger.debug("Prefill phase: req_idx=%d, step_idx=%d", req_idx, step_idx)
        warmup_tokens = await self._cycle(req_idx, step_idx, prefill=True)
        self._prefix_tokens = torch.cat([self._prefix_tokens, warmup_tokens], dim=-1)

        step_idx = 1
        eos_flag = False

        # speculative decoding phase
        # Track accept rate for server→edge transition
        _switched_to_edge = False
        # Reset per-query state
        self._cumul_draft_softmax_sum = 0.0
        self._cumul_draft_softmax_cnt = 0
        self._in_edge_phase = False
        self._edge_phase_tokens = 0
        self._gap_token_ids = []
        self._returning_from_edge = False

        while (
            self._prefix_tokens.numel()
            < self._max_new_tokens + self._num_original_tokens + warmup_tokens.numel()
            and not eos_flag
        ):
            # Server→Edge transition: after sufficient server-verified tokens,
            # switch to edge-only if generation is stable
            # Softmax gate: skip offload check if draft model's softmax
            # confidence is below threshold (draft model is uncertain)
            if self._phase_softmax_threshold is None:
                softmax_ok = True
            elif self._softmax_cumulative and self._cumul_draft_softmax_cnt > 0:
                cumul_avg = self._cumul_draft_softmax_sum / self._cumul_draft_softmax_cnt
                softmax_ok = cumul_avg >= self._phase_softmax_threshold
            else:
                softmax_ok = self._last_draft_softmax >= self._phase_softmax_threshold
            # Progressive early exit: after 80% of generation, force edge
            generated_so_far = self._prefix_tokens.numel() - self._num_original_tokens
            progress_ratio = generated_so_far / max(self._max_new_tokens, 1)
            late_stage = progress_ratio >= 0.8

            if (
                self._phase_switching
                and not _switched_to_edge
                and self._last_confidence >= self._phase_confidence_threshold
                and step_idx >= self._phase_min_tokens
                and (softmax_ok or late_stage)
            ):
                should_offload = False
                offload_reason = ""

                if self._dynamic_offload:
                    ema_rtt = SpecExecClient._shared_ema_server_rtt
                    ema_accept = SpecExecClient._shared_ema_accept_rate
                    ema_draft = SpecExecClient._shared_ema_draft_time
                    ema_edge = SpecExecClient._shared_ema_edge_fwd_cost

                    if all(v is not None for v in [ema_rtt, ema_accept, ema_draft, ema_edge]):
                        server_tput = ema_accept / (ema_draft + ema_rtt)
                        edge_tput = 1.0 / ema_edge
                        ratio = edge_tput / server_tput if server_tput > 0 else float('inf')
                        if ratio > self._offload_threshold:
                            should_offload = True
                            offload_reason = (
                                f"dynamic: ratio={ratio:.2f} > {self._offload_threshold} "
                                f"(edge={edge_tput:.4f}, server={server_tput:.4f}, "
                                f"RTT={ema_rtt:.1f}ms, accept={ema_accept:.1f}, "
                                f"draft={ema_draft:.1f}ms, fwd={ema_edge:.1f}ms)"
                            )
                else:
                    cumul_avg = (self._cumul_draft_softmax_sum / self._cumul_draft_softmax_cnt
                                 if self._cumul_draft_softmax_cnt > 0 else 0.0)
                    should_offload = True
                    offload_reason = (
                        f"fixed: confidence={self._last_confidence:.3f}, "
                        f"softmax={self._last_draft_softmax:.3f}, "
                        f"cumul_avg={cumul_avg:.3f}"
                    )

                if should_offload:
                    self._logger.info(
                        "Server→Edge switch at step %d (%s)", step_idx, offload_reason,
                    )
                    _switched_to_edge = True

            # Phase A→B return: if edge phase exited after generating tokens.
            # gap_token_ids > 0 ensures we've actually been in edge phase
            # (not just switched — _in_edge_phase is set inside _edge_only_cycle)
            if (
                _switched_to_edge
                and self._phase_allow_return
                and not self._in_edge_phase
                and len(self._gap_token_ids) > 0
            ):
                _switched_to_edge = False
                n_gap = len(self._gap_token_ids)
                self._logger.info(
                    "Edge→Server return at step %d (gap=%d tokens, sending for verification)",
                    step_idx, n_gap,
                )
                # Don't rollback here — gap tokens stay committed in prefix.
                # Server will verify via batch forward and return diverge point.
                # Rollback happens in _cycle after receiving gap_accepted.
                self._returning_from_edge = True

            if _switched_to_edge:
                # Save prefix_len RIGHT BEFORE entering edge phase
                # (after any reorder from previous step)
                if not self._in_edge_phase and self._edge_phase_tokens == 0:
                    self._pre_edge_prefix_len = self._tree.prefix_len
                    self._pre_edge_prefix_tokens_len = self._prefix_tokens.size(-1)
                fresh_tokens = self._edge_only_cycle(req_idx, step_idx)
            else:
                self._logger.debug(
                    "Speculative Decoding phase: req_idx=%d, step_idx=%d",
                    req_idx, step_idx,
                )
                fresh_tokens = await self._cycle(req_idx, step_idx)

            eos_positions = (fresh_tokens == self._tokenizer.eos_token_id).nonzero()
            if eos_positions.numel() > 0:
                eos_idx = eos_positions[0, 0].item()
                fresh_tokens = fresh_tokens[: eos_idx + 1]
                eos_flag = True

            self._prefix_tokens = torch.cat([self._prefix_tokens, fresh_tokens], dim=-1)
            step_idx += 1

        if eos_flag:
            self._logger.debug("EOS token found.")
        else:
            self._logger.debug("Max new tokens reached.")

        self._logger.info("Finished generating sequence req_idx=%d", req_idx)
        # Decode only the generated portion (exclude prompt tokens)
        generated_tokens = self._prefix_tokens[0, self._num_original_tokens:]
        generated_text = self._tokenizer.decode(
            generated_tokens, skip_special_tokens=True
        )
        self._logger.info("Generated sequence: \n%s", generated_text)

        # Log per-request summary with generated text (for accuracy evaluation)
        req_summary = {
            "type": "request_summary",
            "client_idx": self._client_idx,
            "req_idx": req_idx,
            "total_steps": step_idx,
            "generated_text": generated_text,
            "switched_to_edge": _switched_to_edge,
            "offload_mode": "dynamic" if self._dynamic_offload else "fixed",
        }
        # Score against benchmark ground truth if available
        accuracy = util.score_benchmark_answer(req_idx, generated_text)
        if accuracy is not None:
            req_summary["accuracy"] = accuracy
        self._result_logger.log(req_summary)

    async def _cycle(self, req_idx: int, step_idx: int, prefill=False) -> torch.Tensor:
        import time as _time
        gap_tokens = None
        returning_from_edge = self._returning_from_edge
        self._returning_from_edge = False

        if returning_from_edge:
            # Collect gap tokens for server verification.
            # Prepend last prefix token so server can verify gap_ids[0] too.
            if self._gap_token_ids:
                raw_gap = torch.cat(self._gap_token_ids).to(self._device)
                last_prefix_tok = self._tree.tokens[self._pre_edge_prefix_len - 1].unsqueeze(0)
                gap_tokens = torch.cat([last_prefix_tok, raw_gap])
                self._logger.info(
                    "A→B return: sending %d gap tokens (incl prefix token) for verification",
                    gap_tokens.numel(),
                )
                self._gap_token_ids = []
            # Disable proactive for this cycle
            if self._proactive_client:
                self._proactive_draft = False
        else:
            if self._gap_token_ids:
                self._gap_token_ids = []

        # Pipelined: check if speculative result arrived via callback
        _spec_verified_this_step = False
        _spec_selection_bytes = b""
        if self._spec_callback_result is not None and not prefill and not returning_from_edge:
            sv, sel_bytes = self._spec_callback_result
            self._spec_callback_result = None
            self._pending_speculative = None
            _spec_verified_this_step = sv
            _spec_selection_bytes = sel_bytes
            if sv:
                self._logger.info("PIPELINED: speculative VERIFIED (via callback, %d sel bytes)", len(sel_bytes))
            else:
                self._logger.info("PIPELINED: speculative MISS (via callback)")
        elif self._pending_speculative is not None:
            self._pending_speculative = None

        # Grow tree (skip when returning — gap tokens are the "draft")
        _cycle_t0 = _time.perf_counter()
        _cycle_abs_ref = getattr(self, '_cycle_abs_ref', _cycle_t0)
        if not hasattr(self, '_cycle_abs_ref'):
            self._cycle_abs_ref = _cycle_t0
        if not returning_from_edge:
            with util.Timing(device=self._device, mode="sync") as draft_t:
                draft_stats = self._grow_tree(prefill)
            draft_t_elapsed = draft_t.elapsed
        else:
            draft_stats = {"forward_t": []}
            draft_t_elapsed = 0.0

        # Update draft time + edge fwd cost EMAs for dynamic offload
        if self._dynamic_offload and not prefill and draft_stats["forward_t"]:
            draft_total = draft_t_elapsed
            if SpecExecClient._shared_ema_draft_time is None:
                SpecExecClient._shared_ema_draft_time = draft_total
            else:
                SpecExecClient._shared_ema_draft_time = (
                    self._ema_alpha * draft_total
                    + (1 - self._ema_alpha) * SpecExecClient._shared_ema_draft_time
                )
            n_fwds = len(draft_stats["forward_t"])
            edge_fwd = draft_t_elapsed / max(n_fwds, 1)
            if SpecExecClient._shared_ema_edge_fwd_cost is None:
                SpecExecClient._shared_ema_edge_fwd_cost = edge_fwd
            else:
                SpecExecClient._shared_ema_edge_fwd_cost = (
                    self._ema_alpha * edge_fwd
                    + (1 - self._ema_alpha) * SpecExecClient._shared_ema_edge_fwd_cost
                )

        # Pass pipelined speculative info to _validate_tree via instance vars
        self._pipelined_spec_verified = _spec_verified_this_step
        self._pipelined_spec_selection = _spec_selection_bytes

        _abs_before_verify = (_time.perf_counter() - _cycle_abs_ref) * 1000
        with util.Timing(device=self._device, mode="sync") as target_t:
            fresh_token_ids, target_stats = await self._validate_tree(
                req_idx, prefill, gap_tokens=gap_tokens
            )
        _abs_after_verify = (_time.perf_counter() - _cycle_abs_ref) * 1000

        # Handle gap divergence: rollback prefix to accepted point
        if returning_from_edge and target_stats.get("gap_total", 0) > 0:
            ga = target_stats["gap_accepted"]
            gt = target_stats["gap_total"]
            gc = target_stats["gap_corrected"]
            if ga < gt:
                # Diverge: discard tokens after diverge point
                n_discard = gt - ga
                self._logger.info(
                    "Gap diverge: accepted %d/%d, discarding %d tokens, corrected=%s, "
                    "pre_edge=%d, new_prefix=%d, tree.prefix=%d, tree.end=%d, "
                    "prefix_tokens=%d",
                    ga, gt, n_discard, gc,
                    self._pre_edge_prefix_len, self._pre_edge_prefix_len + ga,
                    self._tree.prefix_len, self._tree.end,
                    self._prefix_tokens.size(-1),
                )
                # Rollback prefix: keep pre_edge + ga tokens, discard rest
                pre = self._pre_edge_prefix_len
                new_prefix = pre + ga
                # Rollback tree
                self._tree.prefix_len = new_prefix
                self._tree.end = new_prefix
                self._tree.status[: new_prefix] = self._tree.PROMPT
                self._tree._init_attention_mask()
                # Rollback engine KV
                self._engine.gather(
                    torch.arange(new_prefix, device=self._device),
                    torch.arange(new_prefix, device=self._device),
                )
                # Rollback _prefix_tokens: use saved size + accepted gap tokens
                self._prefix_tokens = self._prefix_tokens[:, : self._pre_edge_prefix_tokens_len + ga]
                # Add corrected token from 14B
                if gc is not None:
                    self._tree.add(
                        token_ids=gc,
                        token_positions=torch.tensor([new_prefix], device=self._device),
                        parent_indices=torch.tensor([new_prefix - 1], device=self._device),
                        logprobs=torch.tensor([0.0], device=self._device),
                    )
                    self._tree.prefix_len = self._tree.end
                    self._tree.status[: self._tree.prefix_len - 1] = self._tree.PROMPT
                    self._tree.status[self._tree.prefix_len - 1] = self._tree.CANDIDATE
                    self._tree._init_attention_mask()
                    fresh_token_ids = gc.unsqueeze(0)
                else:
                    fresh_token_ids = torch.tensor([], dtype=torch.long, device=self._device).unsqueeze(0)
                # Log gap verify result with correct accepted count
                n_final_accepted = ga + (1 if gc is not None else 0)  # accepted gaps + corrected
                self._result_logger.log({
                    "client_idx": self._client_idx,
                    "req_idx": req_idx,
                    "step_idx": step_idx,
                    "draft": {"forward": [], "end_to_end": 0},
                    "target": {
                        "client_preprocess": 0, "client_wait": 0,
                        "client_postprocess": 0, "end_to_end": 0,
                        "prefill": 0, "proactive": False, "prev_proactive": False,
                        "proactive_depth_reduction": 0,
                        "phase": "gap_verify",
                    },
                    "num_accepted_tokens": n_final_accepted,
                })

                # Verify consistency
                expected_pt = self._pre_edge_prefix_tokens_len + ga + (1 if gc is not None else 0)
                actual_pt = self._prefix_tokens.size(-1)
                self._logger.info(
                    "Gap rollback done: tree.prefix=%d, tree.end=%d, "
                    "prefix_tokens=%d (expected=%d, %s), "
                    "pre_edge_tree=%d, pre_edge_pt=%d, accepted=%d, "
                    "last_5_tokens=%s",
                    self._tree.prefix_len, self._tree.end,
                    actual_pt, expected_pt,
                    "OK" if actual_pt == expected_pt else "MISMATCH!",
                    self._pre_edge_prefix_len, self._pre_edge_prefix_tokens_len,
                    ga,
                    self._tree.tokens[max(0,self._tree.prefix_len-5):self._tree.prefix_len].tolist(),
                )
                # Skip normal tree processing — tree was drafted on wrong context
                target_stats["num_accepted_tokens"] = fresh_token_ids.size(-1)
                return fresh_token_ids
            else:
                self._logger.info("Gap verify: all %d tokens accepted", gt)
                # All gap tokens confirmed by 14B — prefix is correct.
                # Gap tokens already in _prefix_tokens from Phase A.
                # Reset tree to valid Phase B start state (prefix-only
                # with last token as CANDIDATE for next _grow_tree).
                self._tree.end = self._tree.prefix_len
                self._tree.status[: self._tree.prefix_len - 1] = self._tree.PROMPT
                self._tree.status[self._tree.prefix_len - 1] = self._tree.CANDIDATE
                self._tree._init_attention_mask()
                # Log all-accepted gap tokens
                self._result_logger.log({
                    "client_idx": self._client_idx,
                    "req_idx": req_idx,
                    "step_idx": step_idx,
                    "draft": {"forward": [], "end_to_end": 0},
                    "target": {
                        "client_preprocess": 0, "client_wait": 0,
                        "client_postprocess": 0, "end_to_end": 0,
                        "prefill": 0, "proactive": False, "prev_proactive": False,
                        "proactive_depth_reduction": 0,
                        "phase": "gap_verify",
                    },
                    "num_accepted_tokens": gt,  # all gap tokens accepted
                })
                fresh_token_ids = torch.tensor([], dtype=torch.long, device=self._device).unsqueeze(0)
                return fresh_token_ids

        # Accept rate EMA (for dynamic offload throughput comparison)
        if (self._adaptive_proactive or self._dynamic_offload) and not prefill:
            accept_count = float(fresh_token_ids.size(-1))
            if SpecExecClient._shared_ema_accept_rate is None:
                SpecExecClient._shared_ema_accept_rate = accept_count
            else:
                SpecExecClient._shared_ema_accept_rate = (
                    self._ema_alpha * accept_count
                    + (1 - self._ema_alpha) * SpecExecClient._shared_ema_accept_rate
                )

        _abs_log = (_time.perf_counter() - _cycle_abs_ref) * 1000
        _abs_draft_start = (_cycle_t0 - _cycle_abs_ref) * 1000
        _log_entry = {
            "client_idx": self._client_idx,
            "req_idx": req_idx,
            "step_idx": step_idx,
            "draft": {
                "forward": draft_stats["forward_t"],
                "end_to_end": draft_t_elapsed,
            },
            "target": {
                "client_preprocess": target_stats["preprocess_t"],
                "client_wait": target_stats["wait_t"],
                "client_postprocess": target_stats["postprocess_t"],
                "proactive_draft": target_stats["proactive_draft_t"],
                "end_to_end": target_t.elapsed,
                "prefill": target_stats["prefill"],
                "proactive": target_stats["proactive"],
                "prev_proactive": target_stats["previous_proactive"],
                "proactive_depth_reduction": target_stats["proactive_depth_reduction"],
                "proactive_actual_depth": target_stats["proactive_actual_depth"],
                "proactive_time_budget": target_stats["proactive_time_budget"],
                "ema_server_rtt": target_stats["ema_server_rtt"],
                "ema_accept_rate": SpecExecClient._shared_ema_accept_rate,
                "ema_draft_time": SpecExecClient._shared_ema_draft_time,
                "ema_edge_fwd_cost": SpecExecClient._shared_ema_edge_fwd_cost,
                "server_e2e_ms": target_stats["server_e2e_ms"],
                "draft_softmax": self._last_draft_softmax,
                "draft_entropy": self._last_draft_entropy,
                "draft_margin": self._last_draft_margin,
                "draft_std": self._last_draft_std,
                "draft_softmax_cumul": (self._cumul_draft_softmax_sum / self._cumul_draft_softmax_cnt
                                        if self._cumul_draft_softmax_cnt > 0 else 0.0),
                "phase": "B",
                "abs_draft_start": _abs_draft_start,
                "abs_before_verify": _abs_before_verify,
                "abs_after_verify": _abs_after_verify,
                "abs_log": _abs_log,
            },
            "num_accepted_tokens": target_stats["num_accepted_tokens"],
        }
        if prefill:
            # Populate prefill metadata on the step_idx==0 row so the metric's
            # prefill-throughput aggregation (which filters step_idx==0) has
            # `prompt_tokens` and `prefill_time` to read. `_prefill_elapsed`
            # is 0 in the non-routed path (prefill cost is folded into this
            # cycle's draft+target end_to_end) and non-zero in the routed
            # path (set by `do_prefill`).
            _log_entry["prefill_time"] = self._prefill_elapsed
            _log_entry["router_time"] = self._router_elapsed
            _log_entry["router_pure_time"] = self._router_pure_elapsed
            _log_entry["prompt_tokens"] = int(self._num_original_tokens)
            _log_entry["routing_mode"] = "spec_edge"
        self._result_logger.log(_log_entry)

        return fresh_token_ids

    def _should_use_edge_phase(self) -> bool:
        """Check if current draft confidence is high enough for edge-only."""
        if not self._phase_switching:
            return False

        # If already in edge phase, check max token limit
        if self._in_edge_phase:
            if self._edge_phase_tokens >= self._phase_min_tokens:
                return False  # max tokens reached, exit Phase A
            return self._last_confidence >= self._phase_confidence_threshold

        # Not in edge phase: check if confidence is high enough to enter
        return self._last_confidence >= self._phase_confidence_threshold

    def _edge_only_cycle(self, req_idx: int, step_idx: int) -> torch.Tensor:
        """Phase A: Generate one token using draft model only, no server."""
        self._in_edge_phase = True

        with util.Timing(device=self._device, mode="sync") as draft_t:
            # Simple AR: get logits for last token, sample next
            last_idx = self._tree.prefix_len - 1
            input_ids = self._tree.tokens[last_idx].unsqueeze(0).unsqueeze(0)
            position_ids = self._tree.positions[last_idx].unsqueeze(0).unsqueeze(0)
            cache_batch = torch.zeros(1, dtype=torch.long, device=self._device)
            cache_seq = torch.tensor([last_idx], dtype=torch.long, device=self._device)
            attention_mask = self._tree.amask[..., last_idx:last_idx+1, :]

            logits = self._engine.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch,
                cache_seq_indices=cache_seq,
                attention_mask=attention_mask,
            )

            # Greedy select + record confidence (no extra forward needed)
            probs = torch.softmax(logits[0, -1], dim=-1)
            next_token = probs.argmax().unsqueeze(0)
            self._last_confidence = probs.max().item()

            # Update tree: add token as next prefix
            self._tree.add(
                token_ids=next_token,
                token_positions=self._tree.positions[last_idx] + 1,
                parent_indices=torch.tensor([last_idx], device=self._device),
                logprobs=torch.tensor([0.0], device=self._device),
            )
            self._tree.prefix_len = self._tree.end
            self._tree.status[: self._tree.prefix_len - 1] = self._tree.PROMPT
            self._tree.status[self._tree.prefix_len - 1] = self._tree.CANDIDATE
            # Rebuild causal attention mask for the extended prefix
            self._tree._init_attention_mask()

        fresh_token_ids = next_token.unsqueeze(0)
        self._edge_phase_tokens += 1
        self._gap_token_ids.append(next_token)

        # Check if we should exit edge phase
        should_exit = False
        exit_reason = ""
        if self._last_confidence < self._phase_confidence_threshold and \
           self._edge_phase_tokens >= self._phase_min_tokens:
            should_exit = True
            exit_reason = (
                f"confidence {self._last_confidence:.3f} < "
                f"threshold {self._phase_confidence_threshold:.3f}"
            )
        elif (
            self._phase_max_edge_tokens > 0
            and self._edge_phase_tokens >= self._phase_max_edge_tokens
        ):
            should_exit = True
            exit_reason = (
                f"max edge tokens reached ({self._edge_phase_tokens}/"
                f"{self._phase_max_edge_tokens})"
            )

        if should_exit:
            self._logger.info(
                "Phase A→B: %s after %d tokens",
                exit_reason, self._edge_phase_tokens,
            )
            self._in_edge_phase = False
            self._edge_phase_tokens = 0

        self._result_logger.log(
            {
                "client_idx": self._client_idx,
                "req_idx": req_idx,
                "step_idx": step_idx,
                "draft": {
                    "forward": [],
                    "end_to_end": draft_t.elapsed,
                },
                "target": {
                    "client_preprocess": 0,
                    "client_wait": 0,
                    "client_postprocess": 0,
                    "end_to_end": 0,
                    "prefill": 0,
                    "proactive": False,
                    "prev_proactive": False,
                    "proactive_depth_reduction": 0,
                    "phase": "A",
                },
                "num_accepted_tokens": 0,  # tentative — counted at gap verify
            }
        )

        return fresh_token_ids

    def _grow_tree(self, prefill: bool, should_stop=None):
        self._logger.debug("Growing tree")

        # draft forward times
        draft_forward_times = []
        # Track draft model's logit statistics per forward pass
        _draft_softmax_top1_sum = 0.0
        _draft_entropy_sum = 0.0
        _draft_margin_sum = 0.0
        _draft_std_sum = 0.0
        _draft_stats_cnt = 0

        max_beam_len = self._max_beam_len if not hasattr(self, '_beam_len_override') or self._beam_len_override is None else self._beam_len_override

        # (Bonus KV cache is handled in _build_send_spec before _grow_tree)
        if self._proactive_type == "included" and self._proactive_draft:
            if self._adaptive_proactive:
                proactive_levels = self._last_actual_proactive_depth
            else:
                proactive_levels = config.proactive_max_beam_len
            if hasattr(self, '_last_proactive_depth_reduction'):
                proactive_levels -= self._last_proactive_depth_reduction
            max_beam_len = max(0, self._max_beam_len - proactive_levels)

        if torch.where(self._tree.status == self._tree.CANDIDATE)[0].numel() == 0:
            max_beam_len = 0

        import time as _time_mod
        _iter_wall_times = []
        for cnt in range(max_beam_len):
            _iter_t0 = _time_mod.perf_counter()
            # Preempt: only stop if a verify result arrived AND it's a break
            if should_stop is not None and should_stop():
                self._logger.debug("PREEMPT: grow_tree stopped at depth %d/%d (break detected)", cnt, max_beam_len)
                break
            self._logger.debug("Growing tree: %d / %d", cnt, max_beam_len)

            logits, beam_indices, beam_positions, beam_scores, draft_forward_t = (
                self._process_candidates(prefill)
            )
            prefill = False

            draft_forward_times.append(draft_forward_t)

            # Track logit statistics (skip in pipeline async — 4x .item() CUDA sync per iter)
            if self._phase_switching or self._dynamic_offload or self._verbose:
                with torch.no_grad():
                    probs = torch.softmax(logits, dim=-1)  # [n_beams, vocab]
                    top2 = probs.topk(2, dim=-1)
                    _draft_softmax_top1_sum += top2.values[:, 0].mean().item()
                    _draft_margin_sum += (top2.values[:, 0] - top2.values[:, 1]).mean().item()
                    _draft_entropy_sum += -(probs * probs.log().clamp(min=-100)).sum(dim=-1).mean().item()
                    _draft_std_sum += logits.std(dim=-1).mean().item()
                    _draft_stats_cnt += 1

            (
                next_beam_ids,
                next_beam_positions,
                next_beam_indices,
                beam_logprobs,
            ) = self._get_next_beams(
                logits=logits,
                beam_indices=beam_indices,
                beam_positions=beam_positions,
                beam_scores=beam_scores,
            )

            if next_beam_ids.numel() == 0:
                self._logger.debug("No more beams to grow")
                break

            if (
                self._tree.end - self._tree.prefix_len >= self._max_budget
                and not self._check_new_token_in_budget(beam_logprobs)
            ):
                self._logger.debug("Max budget reached. early stopping")
                break

            # TODO: early exit (stop growing when confidence is low)
            # Will be implemented as a separate feature with its own config.

            self._tree.add(
                token_ids=next_beam_ids,
                token_positions=next_beam_positions,
                parent_indices=next_beam_indices,
                logprobs=beam_logprobs,
            )
            _iter_wall_times.append((_time_mod.perf_counter() - _iter_t0) * 1000)

        if self._tree.end - self._tree.prefix_len >= self._max_budget:
            self._logger.debug("Trimming tree")
            self._trim_by_budget()

        # Cache bonus: forward the deepest CANDIDATE nodes (bonus) to compute
        # Update draft logit statistics
        if _draft_stats_cnt > 0:
            self._last_draft_softmax = _draft_softmax_top1_sum / _draft_stats_cnt
            self._last_draft_entropy = _draft_entropy_sum / _draft_stats_cnt
            self._last_draft_margin = _draft_margin_sum / _draft_stats_cnt
            self._last_draft_std = _draft_std_sum / _draft_stats_cnt
            self._cumul_draft_softmax_sum += self._last_draft_softmax
            self._cumul_draft_softmax_cnt += 1

        return {"forward_t": draft_forward_times, "iter_wall_t": _iter_wall_times}

    def _process_candidates(self, warmup: bool):
        self._logger.debug("Processing candidates")
        candidate_indices = torch.where(
            self._tree.status[: self._tree.end] == self._tree.CANDIDATE
        )[0]

        if candidate_indices.numel() > self._max_n_beams:
            self._logger.debug("Choosing top %d candidates", self._max_n_beams)
            cumulative_logprobs = self._tree.logprobs[candidate_indices]
            top_k_indices = cumulative_logprobs.topk(
                k=self._max_n_beams, sorted=False
            ).indices
            candidate_indices = candidate_indices[top_k_indices]
            candidate_indices, _ = candidate_indices.sort()

        if warmup:
            if not self._prefill_done:
                prefill_input_indices = torch.arange(
                    candidate_indices.min().item(), device=self._device
                )
                prefill_input_ids = self._tree.tokens[prefill_input_indices].unsqueeze(0)
                prefill_position_ids = self._tree.positions[
                    prefill_input_indices
                ].unsqueeze(0)
                prefill_cache_seq_indices = prefill_input_indices
                prefill_attention_mask = self._tree.amask[..., prefill_input_indices, :]

                self._engine.prefill(
                    input_ids=prefill_input_ids,
                    position_ids=prefill_position_ids,
                    batch_idx=0,
                    cache_seq_indices=prefill_cache_seq_indices,
                    attention_mask=prefill_attention_mask,
                )
            else:
                self._logger.debug("Skipping prefill (already done via do_prefill)")

        input_indices = candidate_indices

        input_indices = candidate_indices

        input_ids = self._tree.tokens[input_indices].unsqueeze(0)
        position_ids = self._tree.positions[input_indices].unsqueeze(0)
        cache_seq_indices = input_indices
        cache_batch_indices = torch.full_like(
            cache_seq_indices, 0, dtype=torch.long, device=self._device
        )
        attention_mask = self._tree.amask[..., input_indices, :]

        if self._verbose:
            self._logger.info(
                "_process_candidates: candidates=%s, input_shape=%s, "
                "attn_shape=%s, attn_numel=%d, pos=%s, tree.prefix=%d, tree.end=%d",
                candidate_indices.tolist()[:5],
                list(input_ids.shape),
                list(attention_mask.shape),
                attention_mask.numel(),
                position_ids[0].tolist()[:5],
                self._tree.prefix_len, self._tree.end,
            )

        with util.Timing(device=self._device, mode=self._draft_forward_time_mode) as t:
            logits = self._engine.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
            )

        self._tree.status[candidate_indices] = self._tree.PROCESSED
        beam_scores = self._tree.logprobs[candidate_indices]
        beam_positions = self._tree.positions[candidate_indices]
        logits = logits[0, -candidate_indices.size(-1) :, :]

        return (logits, candidate_indices, beam_positions, beam_scores, t.elapsed)

    def _get_next_beams(
        self,
        logits: torch.Tensor,
        beam_indices: torch.Tensor,
        beam_positions: torch.Tensor,
        beam_scores: torch.Tensor,
    ):
        self._logger.debug("Getting next beams")
        DECAY_FACTOR = np.log(0.9)

        logprobs = torch.log_softmax(logits, dim=-1)  # shape: [n_beams, vocab_size]
        logprobs_k = logprobs.topk(
            k=self._max_branch_width, dim=-1, sorted=False
        )  # shape: [n_beams, max_branch_width]
        leaves_ids = logprobs_k.indices
        leaves_probs = logprobs_k.values

        flat_incoming_probs = (
            beam_scores.unsqueeze(-1) + DECAY_FACTOR + leaves_probs
        ).flatten()
        flat_incoming_ids = leaves_ids.flatten()

        joint_probs = torch.concat(
            [
                self._tree.logprobs[self._tree.prefix_len : self._tree.end],
                flat_incoming_probs,
            ]
        )

        if (
            joint_probs.size(-1) > self._max_budget
            or joint_probs.size(-1) + (self._tree.end - self._tree.prefix_len)
            > self._max_len
        ):
            min_joint_prob = joint_probs.topk(
                k=self._max_budget, sorted=False, dim=-1
            ).values.min()

            flat_best_mask = torch.where(flat_incoming_probs >= min_joint_prob)[0]
            flat_best_probs = flat_incoming_probs[flat_best_mask]
            flat_best_indices = flat_best_mask
            best_children_token_ids = flat_incoming_ids[flat_best_indices]

            if flat_best_indices.size(-1) + self._tree.end > self._max_len:
                raise NotImplementedError("Implement trim budget")

        else:
            flat_best_probs = flat_incoming_probs
            flat_best_indices = torch.arange(
                flat_incoming_probs.size(0), device=logits.device
            )
            best_children_token_ids = flat_incoming_ids

        best_hypo_ids = flat_best_indices // self._max_branch_width
        best_beam_indices = beam_indices[best_hypo_ids]
        best_children_positions = beam_positions[best_hypo_ids] + 1

        return (
            best_children_token_ids,
            best_children_positions,
            best_beam_indices,
            flat_best_probs,
        )

    def _check_new_token_in_budget(self, cumulative_beam_scores: torch.Tensor):
        lowest_tree_logprob = (
            self._tree.logprobs[self._tree.prefix_len : self._tree.end]
            .topk(k=self._max_budget, dim=-1, sorted=False)
            .values.min()
        )
        best_new_logprob = cumulative_beam_scores.max()

        return best_new_logprob >= lowest_tree_logprob

    def _trim_by_budget(self):
        src_indices = (
            self._tree.logprobs[self._tree.prefix_len : self._tree.end]
            .topk(k=self._max_budget, sorted=False)
            .indices
            + self._tree.prefix_len
        )
        dest_indices = torch.arange(
            self._tree.prefix_len,
            self._tree.prefix_len + src_indices.size(-1),
            device=self._device,
        )

        self._tree.gather(src_indices, dest_indices)
        self._engine.gather(src_indices, dest_indices)

    async def _validate_tree(self, req_idx: int, prefill=False, gap_tokens=None):
        self._logger.debug("Validating tree")

        with util.Timing(
            device=self._device, mode=self._target_time_mode
        ) as preprocess_t:
            target_token_map_bool = (
                self._tree.status[: self._tree.end] >= self._tree.PROCESSED
            )
            target_token_map_bool[: self._tree.prefix_len] = False
            target_token_indices = torch.where(target_token_map_bool)[0]
            target_parent_indices = self._tree.parents[: self._tree.end][
                target_token_map_bool
            ]

            input_token_map_bool = target_token_map_bool.clone()
            if target_parent_indices.numel() > 0:
                input_token_map_bool[target_parent_indices] = True

            # No candidates and no gap: nothing to validate, return bonus token only
            if target_token_indices.numel() == 0 and gap_tokens is None:
                self._logger.info("No candidates to validate, returning bonus token only")
                # Just accept the proactive bonus token if available
                fresh = torch.tensor([], dtype=torch.long, device=self._device)
                stats = {
                    "preprocess_t": preprocess_t.elapsed,
                    "wait_t": 0.0,
                    "postprocess_t": 0.0,
                    "num_accepted_tokens": 0,
                    "prefill": 0,
                    "previous_proactive": self._previous_proactive_draft,
                    "proactive": self._proactive_draft,
                    "proactive_depth_reduction": 0,
                    "proactive_actual_depth": 0,
                    "proactive_time_budget": SpecExecClient._shared_proactive_time_budget,
                    "ema_server_rtt": SpecExecClient._shared_ema_server_rtt if self._adaptive_proactive else None,
                    "server_e2e_ms": 0.0,
                    "proactive_draft": 0.0,
                }
                return fresh, stats

            # Gap-only request: no tree candidates, just send gap tokens
            # for server verification. Build minimal valid tree input.
            if target_token_indices.numel() == 0 and gap_tokens is not None:
                # Minimal input: just the last prefix token (parent of gap)
                last_idx = self._tree.prefix_len - 1
                input_token_map_bool[last_idx] = True
                # Dummy target: last prefix token as both target and parent
                target_token_indices = torch.tensor([last_idx], device=self._device)
                target_parent_indices = torch.tensor(
                    [max(0, last_idx - 1)], device=self._device
                )

            # Ensure input (+ gap tokens if Phase B) doesn't exceed server limit.
            # Use expanded budget when gap tokens are in tree (rollback verify).
            n_gap_reserved = gap_tokens.numel() if gap_tokens is not None else 0
            n_input = input_token_map_bool.sum().item()
            effective_budget = self._max_n_beams + 1 + self._phase_max_edge_tokens
            if n_input + n_gap_reserved > effective_budget:
                # Drop lowest-logprob non-prefix PROCESSED nodes to fit
                excess = int(n_input + n_gap_reserved - (self._max_n_beams + 1))
                non_prefix_processed = target_token_indices
                if non_prefix_processed.numel() > excess:
                    drop_indices = (
                        self._tree.logprobs[non_prefix_processed]
                        .topk(k=excess, largest=False)
                        .indices
                    )
                    drop_tree_indices = non_prefix_processed[drop_indices]
                    target_token_map_bool[drop_tree_indices] = False
                    input_token_map_bool[drop_tree_indices] = False
                    target_token_indices = torch.where(target_token_map_bool)[0]
                    target_parent_indices = self._tree.parents[: self._tree.end][
                        target_token_map_bool
                    ]

            input_ids = self._tree.tokens[: self._tree.end][
                input_token_map_bool
            ].unsqueeze(0)
            position_ids = self._tree.positions[: self._tree.end][
                input_token_map_bool
            ].unsqueeze(0)
            cache_seq_indices = torch.where(input_token_map_bool)[0]
            attention_mask = self._tree.amask[..., cache_seq_indices, :]

            if self._verbose:
                self._logger.info(
                    "validate_tree: prefix=%d end=%d n_target=%d n_input=%d "
                    "input_shape=%s cache_seq=%s positions=%s parents=%s gap=%s",
                    self._tree.prefix_len, self._tree.end,
                    target_token_indices.numel(), input_ids.size(-1),
                    list(input_ids.shape),
                    cache_seq_indices.tolist()[:15],
                    position_ids[0].tolist()[:15],
                    target_parent_indices.tolist()[:15],
                    gap_tokens.numel() if gap_tokens is not None else 0,
                )

        # Phase B entry: prepend gap tokens to verify input so server
        # processes gap + tree in a single forward pass (no separate prefill)
        n_gap = 0
        if gap_tokens is not None and gap_tokens.numel() > 0:
            n_gap = gap_tokens.numel()
            gap_start = self._tree.prefix_len - n_gap

            # Gap token positions and cache indices
            gap_pos = torch.arange(
                gap_start, gap_start + n_gap, device=self._device
            )
            gap_cache = gap_pos.clone()

            # Gap attention: causal over prefix + previous gap tokens
            gap_attn = torch.zeros(
                1, 1, n_gap, self._engine.max_len,
                dtype=self._dtype, device=self._device,
            )
            for i in range(n_gap):
                gap_attn[0, 0, i, : gap_start + i + 1] = 1.0

            # Tree candidates' attention: extend to also attend to gap tokens
            # (already in tree.amask since gap tokens are part of prefix)

            # Prepend gap to input
            input_ids = torch.cat([
                gap_tokens.unsqueeze(0),
                input_ids,
            ], dim=-1)
            position_ids = torch.cat([
                gap_pos.unsqueeze(0),
                position_ids,
            ], dim=-1)
            cache_seq_indices = torch.cat([gap_cache, cache_seq_indices])
            attention_mask = torch.cat([gap_attn, attention_mask], dim=2)

            if self._verbose:
                self._logger.debug(
                    "Phase B: merged %d gap + %d tree = %d total input",
                    n_gap, input_ids.size(-1) - n_gap, input_ids.size(-1),
                )

        if self._verbose:
            self._logger.debug("validate_tree: input_ids shape=%s, tree.end=%s, tree.prefix_len=%s",
                              input_ids.shape, self._tree.end, self._tree.prefix_len)

        with util.Timing(device=self._device, mode=self._target_time_mode) as wait_t:
            prefix = self._prompt if prefill else None

            import time as _time
            _vt0 = _time.perf_counter()
            t_request_sent = _vt0

            target_result = asyncio.create_task(
                self._validator.request(
                    client_idx=self._client_idx,
                    req_idx=req_idx,
                    input_ids=input_ids,
                    position_ids=position_ids,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                    parent_indices=target_parent_indices,
                    prefill=prefill,
                    prefix=prefix,
                    gap_token_ids=gap_tokens,
                    gap_start_position=self._pre_edge_prefix_len if gap_tokens is not None else 0,
                )
            )
            _vt1 = _time.perf_counter()
            await asyncio.sleep(0.00001)
            _vt2 = _time.perf_counter()

            proactive_depth_reduction = 0
            proactive_draft_t = 0.0
            actual_proactive_depth = 0
            avg_forward_cost = None
            root_leaf_idx = None
            root_token_id = None
            proactive_tree_prefix_len = 0
            proactive_tree_end = 0
            if self._proactive_client is not None:
                with util.Timing(device=self._device, mode="sync") as _pro_t:
                    (
                        root_leaf_idx,
                        root_token_id,
                        proactive_tree_prefix_len,
                        proactive_tree_end,
                        proactive_depth_reduction,
                        actual_proactive_depth,
                        avg_forward_cost,
                    ) = self._proactive_client.draft(
                        time_budget=SpecExecClient._shared_proactive_time_budget if self._adaptive_proactive else None,
                    )
                proactive_draft_t = _pro_t.elapsed
            _vt3 = _time.perf_counter()

            # Pipelined verification: send proactive tree to server speculatively
            # Only useful when latency > 0 (otherwise adds overhead without benefit)
            speculative_result = None
            _use_pipelined = os.environ.get("SPECEDGE_PIPELINED", "0") == "1"
            _has_latency = getattr(config, 'additional_latency_ms', 0) > 0
            if (
                _use_pipelined
                and _has_latency
                and self._proactive_client is not None
                and root_leaf_idx is not None
                and root_token_id is not None
                and proactive_tree_end > proactive_tree_prefix_len
                and self._pending_speculative is None  # don't overlap with previous
                and not prefill
            ):
                # Build speculative request from proactive tree (trim to max_n_beams)
                pro_start = proactive_tree_prefix_len
                pro_end = min(proactive_tree_end, pro_start + self._max_n_beams)
                spec_n = pro_end - pro_start
                if spec_n <= 0:
                    speculative_result = None
                else:
                    spec_input_ids = self._tree.tokens[pro_start:pro_end].unsqueeze(0)
                    spec_position_ids = self._tree.positions[pro_start:pro_end].unsqueeze(0)
                    spec_cache_seq = torch.arange(pro_start, pro_end, device=self._device)
                    spec_parent_indices = self._tree.parents[pro_start:pro_end]
                    spec_attention_mask = self._tree.amask[..., pro_start:pro_end, :]

                    speculative_result = asyncio.create_task(
                        self._validator.request(
                            client_idx=self._client_idx,
                            req_idx=req_idx,
                            input_ids=spec_input_ids,
                            position_ids=spec_position_ids,
                            cache_seq_indices=spec_cache_seq,
                            attention_mask=spec_attention_mask,
                            parent_indices=spec_parent_indices,
                            speculative=True,
                            speculative_token_id=root_token_id,
                        )
                    )
                    await asyncio.sleep(0.00001)  # yield to send speculative request
                    self._logger.info(
                        "PIPELINED: sent speculative tree (%d tokens, predicted_token=%s)",
                        spec_n,
                        root_token_id.item() if root_token_id is not None else "?",
                    )

            # Check if server finished during proactive (before awaiting)
            _server_done_early = target_result.done()

            result = target_result.result() if _server_done_early else await target_result
            _vt4 = _time.perf_counter()
            selection, prefill_cnt, server_e2e_ms = result[0], result[1], result[2]

            if os.environ.get("SPECEDGE_PROFILE") == "1":
                self._logger.info(
                    "VALIDATE_DETAIL: create_task=%.2f sleep=%.2f proactive=%.2f "
                    "await_result=%.2f total=%.2f server_done_early=%s server_fwd=%.1fms",
                    (_vt1-_vt0)*1000, (_vt2-_vt1)*1000, (_vt3-_vt2)*1000,
                    (_vt4-_vt3)*1000, (_vt4-_vt0)*1000,
                    _server_done_early, server_e2e_ms,
                )
            gap_accepted = result[3] if len(result) > 3 else 0
            gap_total_returned = result[4] if len(result) > 4 else 0
            gap_corrected = result[5] if len(result) > 5 else None

            # Register callback on speculative task — fires when gRPC resolves
            spec_verified = False
            if speculative_result is not None:
                def _spec_done_cb(task, self_ref=self):
                    try:
                        sr = task.result()
                        sv = sr[6] if len(sr) > 6 else False
                        sel_bytes = sr[7] if len(sr) > 7 else b""
                        self_ref._spec_callback_result = (sv, sel_bytes)
                    except Exception:
                        self_ref._spec_callback_result = (False, b"")
                    self_ref._pending_speculative = None  # clear immediately
                speculative_result.add_done_callback(_spec_done_cb)

                # Check if callback already fired (server processes spec right
                # after tree_N, so response may have arrived during our await)
                await asyncio.sleep(0.001)  # tiny yield for callback delivery
                if self._spec_callback_result is not None:
                    sv, sel_bytes = self._spec_callback_result
                    self._spec_callback_result = None
                    spec_verified = sv
                    if sv:
                        self._pipelined_spec_verified = True
                        self._pipelined_spec_selection = sel_bytes
                        self._logger.info("PIPELINED: spec VERIFIED in same step (%d sel bytes)", len(sel_bytes))
                    else:
                        self._logger.info("PIPELINED: spec MISS in same step")
                else:
                    self._pending_speculative = speculative_result

            # Update EMAs for adaptive proactive and/or dynamic offload
            if (self._adaptive_proactive or self._dynamic_offload) and self._proactive_client is not None and not prefill:
                _t_after_result = _time.perf_counter()
                total_wait_ms = (_t_after_result - t_request_sent) * 1000
                # Measure how long we actually waited for server AFTER proactive finished.
                # If await_result is short → server was already done → proactive was bottleneck.
                # If await_result is long → server was bottleneck → can measure network overhead.
                await_result_ms = (_t_after_result - _vt3) * 1000 if os.environ.get("SPECEDGE_PROFILE") == "1" else (total_wait_ms - proactive_draft_t - 2.0)
                server_was_bottleneck = _server_done_early or await_result_ms > 5.0

                if server_was_bottleneck:
                    # Server genuinely slower than proactive — network = await_result - (server - proactive overlap)
                    # Simpler: network = total_wait - server_e2e - proactive (when they don't overlap)
                    # But they DO overlap. Better: network ≈ await_result only.
                    # await_result = time after proactive until server response received
                    # = server_remaining + network_return
                    # server_remaining = server_e2e - proactive (if proactive < server)
                    # network = await_result - max(server_e2e - proactive_draft_t, 0)
                    server_remaining = max(server_e2e_ms - proactive_draft_t, 0)
                    network_ms = await_result_ms - server_remaining
                    SpecExecClient._shared_network_overhead = max(network_ms, 1.0)

                # RTT = server_e2e + network overhead (always available)
                net = getattr(SpecExecClient, '_shared_network_overhead', 5.0)
                server_rtt_ms = server_e2e_ms + net
                if SpecExecClient._shared_ema_server_rtt is None:
                    SpecExecClient._shared_ema_server_rtt = server_rtt_ms
                else:
                    SpecExecClient._shared_ema_server_rtt = (
                        self._ema_alpha * server_rtt_ms
                        + (1 - self._ema_alpha) * SpecExecClient._shared_ema_server_rtt
                    )
                if avg_forward_cost is not None:
                    if SpecExecClient._shared_ema_forward_cost is None:
                        SpecExecClient._shared_ema_forward_cost = avg_forward_cost
                    else:
                        SpecExecClient._shared_ema_forward_cost = (
                            self._ema_alpha * avg_forward_cost
                            + (1 - self._ema_alpha) * SpecExecClient._shared_ema_forward_cost
                        )
                # Budget = client_wait EMA (actual time from send to receive),
                # not server_rtt which misses send-side latency.
                # total_wait_ms includes: send_latency + server_e2e + recv_latency + network
                if SpecExecClient._shared_ema_client_wait is None:
                    SpecExecClient._shared_ema_client_wait = total_wait_ms
                else:
                    SpecExecClient._shared_ema_client_wait = (
                        self._ema_alpha * total_wait_ms
                        + (1 - self._ema_alpha) * SpecExecClient._shared_ema_client_wait
                    )
                SpecExecClient._shared_proactive_time_budget = (
                    SpecExecClient._shared_ema_client_wait * self._safety_margin
                )

        with util.Timing(
            device=self._device, mode=self._target_time_mode
        ) as postprocess_t:
            # If gap tokens were prepended, strip them from selection
            if n_gap > 0:
                selection = selection[n_gap:]

            # Gap-only request: skip tree acceptance, return minimal result.
            # Gap verify results are handled in _cycle after this returns.
            if gap_tokens is not None and gap_total_returned > 0:
                fresh_token_ids = torch.tensor([], dtype=torch.long, device=self._device)
                stats = {
                    "preprocess_t": preprocess_t.elapsed,
                    "wait_t": 0.0,
                    "postprocess_t": 0.0,
                    "num_accepted_tokens": 0,
                    "prefill": prefill_cnt,
                    "previous_proactive": False,
                    "proactive": False,
                    "proactive_depth_reduction": 0,
                    "proactive_actual_depth": 0,
                    "proactive_time_budget": None,
                    "ema_server_rtt": None,
                    "server_e2e_ms": server_e2e_ms,
                    "gap_accepted": gap_accepted,
                    "gap_total": gap_total_returned,
                    "gap_corrected": gap_corrected,
                }
                return fresh_token_ids, stats

            interim_t = torch.ones_like(self._tree.tokens[: self._tree.end])
            interim_t[input_token_map_bool] = selection

            draft_token_choices = self._tree.tokens[: self._tree.end][
                target_token_map_bool
            ]
            target_token_choices = interim_t[target_parent_indices]

            accept_flags = draft_token_choices == target_token_choices

            accept_indices = target_token_indices[accept_flags]

            accept_mask = torch.zeros(self._tree.end, device=self._device)
            accept_mask[: self._tree.prefix_len] = 1
            accept_mask[accept_indices] = 1
            accepted_amask = attention_mask[0, 0, :, : self._tree.end] * accept_mask

            mask_row_sums = (
                attention_mask[0, 0, :, : self._tree.end].sum(dim=1).to(torch.long)
            )

            seq_lengths = accepted_amask.sum(dim=1).to(torch.long)
            best_seq_idx = (mask_row_sums * (mask_row_sums == seq_lengths)).argmax()
            best_seq_mask = attention_mask[0, 0, best_seq_idx, : self._tree.end].to(
                torch.bool
            )

            fresh_token_indices = (
                torch.where(best_seq_mask[self._tree.prefix_len :])[0]
                + self._tree.prefix_len
            )
            fresh_token_ids = self._tree.tokens[fresh_token_indices]

            last_accepted_token_idx = (
                fresh_token_indices[-1]
                if fresh_token_indices.numel() > 0
                else torch.tensor([self._tree.prefix_len - 1])
            ).to(self._device)

            # add one bonus token to num of accepted tokens
            self._logger.debug(
                "Num of accepted tokens: %d", fresh_token_indices.numel() + 1
            )

            extra_token_id = torch.tensor(
                [interim_t[last_accepted_token_idx]], device=self._device
            )

            if self._proactive_client is not None:
                self._previous_proactive_draft = self._proactive_draft

            # Check proactive match, accounting for depth reduction
            proactive_match = False
            if (
                self._proactive_client is not None
                and root_leaf_idx is not None  # type: ignore
            ):
                if proactive_depth_reduction == 0:
                    # Standard match: anchor is last accepted, bonus token
                    # matches predicted token
                    proactive_match = (
                        root_leaf_idx == last_accepted_token_idx  # type: ignore
                        and extra_token_id == root_token_id  # type: ignore
                    )
                elif fresh_token_indices.numel() > proactive_depth_reduction:
                    # Depth-reduced match: anchor is N steps back in accepted
                    # path, and the token at anchor+1 matches predicted token
                    match_anchor = fresh_token_indices[
                        -(1 + proactive_depth_reduction)
                    ]

                    if (
                        self._proactive_client._multi_child_tokens is not None
                    ):
                        # Multi-child mode: check if last accepted token
                        # is among ANY of the proactive tree's children
                        last_accepted_token = self._tree.tokens[
                            fresh_token_indices[-proactive_depth_reduction]
                        ]
                        proactive_match = (
                            root_leaf_idx == match_anchor  # type: ignore
                            and (
                                last_accepted_token
                                == self._proactive_client._multi_child_tokens
                            ).any()
                        )
                    else:
                        # Single-child mode: exact token match
                        match_token = self._tree.tokens[
                            fresh_token_indices[-proactive_depth_reduction]
                        ]
                        proactive_match = (
                            root_leaf_idx == match_anchor  # type: ignore
                            and match_token == root_token_id  # type: ignore
                        )

            # For depth_reduction > 0: also check if bonus(d5) matches
            # any d5' candidate in the saved proactive tree
            _proactive_start = proactive_tree_prefix_len
            if proactive_match and proactive_depth_reduction > 0:
                saved = self._proactive_client._saved_data
                if saved is not None:
                    # d5' candidates are children of proactive root (d4')
                    # In saved data, parents are stored with original indices
                    pro_start = saved["pro_start"]
                    d4_root_pos = pro_start  # first node = d4' root
                    saved_parents = saved["parents"]
                    saved_tokens = saved["tokens"]

                    # Find d5' nodes (children of d4' root)
                    matched_d5_offset = None
                    for i in range(1, len(saved_parents)):
                        if saved_parents[i] == d4_root_pos and saved_tokens[i] == extra_token_id:
                            matched_d5_offset = i
                            break

                    if matched_d5_offset is not None:
                        # d5 matched! Use proactive from matched d5' position
                        _proactive_start = pro_start + matched_d5_offset
                    else:
                        # d5 didn't match → discard proactive
                        proactive_match = False

            if proactive_match:
                self._proactive_draft = True
                self._last_proactive_depth_reduction = proactive_depth_reduction
                self._last_actual_proactive_depth = actual_proactive_depth
                # Restore proactive data into tree before reorder
                saved = self._proactive_client._saved_data
                if saved is not None:
                    ps, pe = saved["pro_start"], saved["pro_end"]
                    self._tree.tokens[ps:pe] = saved["tokens"]
                    self._tree.positions[ps:pe] = saved["positions"]
                    self._tree.parents[ps:pe] = saved["parents"]
                    self._tree.status[ps:pe] = saved["status"]
                    self._tree.logprobs[ps:pe] = saved["logprobs"]
                    self._tree.amask[..., ps:pe, :pe] = saved["amask"]
                    kv = self._engine._past_key_values
                    kv.k_cache[:, 0, :, ps:pe, :] = saved["k_cache"]
                    kv.v_cache[:, 0, :, ps:pe, :] = saved["v_cache"]
                    self._proactive_client._saved_data = None

                # Pipelined: BEFORE reorder, consume speculative selection.
                # At this point tree[ps:pe] has proactive data restored.
                # spec_sel[i] = server's output for beam i (= tree[ps+i]).
                # Find accepted chain: spec_sel[parent_beam] == child_token.
                _spec_extra_tokens = 0
                if self._pipelined_spec_verified and self._pipelined_spec_selection:
                    try:
                        spec_sel = util.decode(
                            self._pipelined_spec_selection, self._device,
                            torch.long, (-1,)
                        )
                        # ps = proactive start in tree. spec beam 0 = tree[ps].
                        # Candidates are tree[ps+1 : pe] with parents in [ps:pe].
                        pro_tokens = self._tree.tokens[ps:pe]
                        pro_parents = self._tree.parents[ps:pe]
                        n_pro = pe - ps

                        # Find longest accepted chain starting from beam 0's selection
                        # Chain: spec_sel[0] → find child with that token → spec_sel[child_beam] → ...
                        accepted_chain = []
                        current_beam = 0  # start from proactive root

                        for depth in range(n_pro - 1):
                            predicted_next = spec_sel[current_beam].item()
                            # Find child of current_beam whose token matches
                            found = False
                            for j in range(1, n_pro):
                                parent_beam = (pro_parents[j] - ps).item()
                                if parent_beam == current_beam and pro_tokens[j].item() == predicted_next:
                                    accepted_chain.append(j)
                                    current_beam = j
                                    found = True
                                    break
                            if not found:
                                break

                        _spec_extra_tokens = len(accepted_chain)
                        if _spec_extra_tokens > 0:
                            # These tokens will be accepted after reorder.
                            # Add them to fresh_token_ids.
                            spec_fresh = pro_tokens[torch.tensor(accepted_chain, device=self._device)]
                            fresh_token_ids = torch.cat([fresh_token_ids, spec_fresh], dim=-1)
                            self._logger.info(
                                "PIPELINED: consumed %d speculative tokens! chain=%s",
                                _spec_extra_tokens, accepted_chain[:5],
                            )
                        else:
                            self._logger.debug(
                                "PIPELINED: spec verified, 0 chain. sel[0]=%d pro_tokens=%s",
                                spec_sel[0].item(), pro_tokens[1:6].tolist(),
                            )
                    except Exception as e:
                        self._logger.warning("PIPELINED: spec consumption error: %s", e)
                    self._pipelined_spec_verified = False
                    self._pipelined_spec_selection = b""

                self._reorder_by_sequence_proactive(
                    best_seq_mask,
                    _proactive_start,  # type: ignore
                    proactive_tree_end,  # type: ignore
                )
            else:
                self._proactive_draft = False
                self._last_proactive_depth_reduction = 0
                self._last_actual_proactive_depth = 0
                self._reorder_by_sequence(best_seq_mask)
                self._tree.add(
                    token_ids=extra_token_id,
                    token_positions=self._tree.positions[self._tree.end - 1] + 1,
                    parent_indices=torch.tensor(
                        [self._tree.end - 1], device=self._device
                    ),
                    logprobs=torch.tensor([0.0], device=self._device),
                )
                self._tree.prefix_len = self._tree.end
                self._tree.status[: self._tree.prefix_len - 1] = self._tree.PROMPT

            fresh_token_ids = torch.cat(
                [fresh_token_ids, extra_token_id], dim=-1
            ).unsqueeze(0)

        # Update confidence for phase switching decision.
        # Use the logprobs from _grow_tree's last processed candidates
        # as a proxy for current generation confidence.
        if self._phase_switching and fresh_token_ids.numel() > 0:
            # Confidence = how "easy" the accepted tokens were.
            # Use acceptance rate as proxy: more accepted = more confident.
            self._last_confidence = min(
                fresh_token_ids.size(-1) / (self._max_beam_len + 1), 1.0
            )

        stats = {
            "preprocess_t": preprocess_t.elapsed,
            "wait_t": wait_t.elapsed,
            "postprocess_t": postprocess_t.elapsed,
            "proactive_draft_t": proactive_draft_t,
            "num_accepted_tokens": fresh_token_ids.size(-1),
            "prefill": prefill_cnt,
            "previous_proactive": self._previous_proactive_draft
            if self._proactive_client
            else False,
            "proactive": self._proactive_draft if self._proactive_client else False,
            "proactive_depth_reduction": proactive_depth_reduction
            if self._proactive_client
            else 0,
            "proactive_actual_depth": actual_proactive_depth,
            "proactive_time_budget": SpecExecClient._shared_proactive_time_budget,
            "ema_server_rtt": SpecExecClient._shared_ema_server_rtt if self._adaptive_proactive else None,
            "server_e2e_ms": server_e2e_ms,
            "gap_accepted": gap_accepted,
            "gap_total": gap_total_returned,
            "gap_corrected": gap_corrected,
        }

        return fresh_token_ids, stats

    def _reorder_by_sequence(self, seq_mask: torch.Tensor):
        """
        Reorder the tree and engine's kv cache according to the validated sequence.

        Args:
            seq_mask: Sequence Mask
        """

        seq_indices = torch.where(seq_mask != 0)[0]

        self._engine.gather(
            seq_indices,
            torch.arange(seq_indices.size(-1), device=self._device),
        )

        self._tree.reorder_by_sequence(seq_mask, seq_indices)

    def _reorder_by_sequence_proactive(
        self,
        seq_mask: torch.Tensor,
        proactive_tree_prefix_len: int,
        proactive_tree_end: int,
    ):
        """
        Reorders the tree and engine's kv cache in a valid sequence
        when the tree generated by Proactive Draft is valid.

        Args:
            seq_mask: Sequence Mask
            proactive_tree_prefix_len: Start of the tree generated by Proactive Draft
            proactive_tree_end: End of the tree generated by Proactive Draft
        """
        seq_indices = torch.where(seq_mask != 0)[0]
        max_src_idx = proactive_tree_end
        mapping_tensor = torch.full(
            (max_src_idx,), -1, dtype=torch.long, device=self._device
        )

        # Original Draft Tree

        new_prefix_len = int(torch.sum(seq_mask).item())
        if torch.any(seq_mask[self._tree.prefix_len :]):
            src_indices = seq_indices[seq_indices >= self._tree.prefix_len]
            dest_indices = torch.arange(
                self._tree.prefix_len, new_prefix_len, device=self._device
            )
            mapping_tensor[src_indices] = dest_indices

            self._tree.tokens[dest_indices] = self._tree.tokens[src_indices]
            self._tree.positions[dest_indices] = dest_indices
            self._tree.parents[dest_indices] = dest_indices - 1
            self._tree.status[dest_indices] = self._tree.GENERATED

        # Proactive Tree

        src_indices = torch.arange(
            proactive_tree_prefix_len, proactive_tree_end, device=self._device
        )
        dest_indices = torch.arange(
            new_prefix_len,
            new_prefix_len + proactive_tree_end - proactive_tree_prefix_len,
            device=self._device,
        )
        mapping_tensor[src_indices] = dest_indices

        self._tree.tokens[dest_indices] = self._tree.tokens[src_indices]
        self._tree.positions[dest_indices] = self._tree.positions[src_indices]
        self._tree.parents[dest_indices] = mapping_tensor[
            self._tree.parents[src_indices]
        ]
        self._tree.status[dest_indices] = self._tree.status[src_indices]
        self._tree.logprobs[dest_indices] = self._tree.logprobs[src_indices]
        self._tree.amask[
            ...,
            dest_indices,
            new_prefix_len : new_prefix_len
            + proactive_tree_end
            - proactive_tree_prefix_len,
        ] = self._tree.amask[
            ..., src_indices, proactive_tree_prefix_len:proactive_tree_end
        ]

        self._tree.end = new_prefix_len + proactive_tree_end - proactive_tree_prefix_len
        self._tree.prefix_len = new_prefix_len + 1

        self._tree.status[: self._tree.prefix_len - 1] = self._tree.PROMPT
        self._tree.status[self._tree.prefix_len - 1 : self._tree.prefix_len + 1] = (
            self._tree.PROCESSED
        )
        self._tree.status[self._tree.status == self._tree.POST_CANDIDATE] = (
            self._tree.CANDIDATE
        )
        self._tree.status[self._tree.status == self._tree.POST_PROCESSED] = (
            self._tree.PROCESSED
        )

        self._tree.logprobs[self._tree.end :].zero_()
        # FIXME: change to public property access
        self._tree._data[:, self._tree.end :].zero_()

        _causal_mask = torch.tril(
            torch.ones(
                self._tree.prefix_len,
                self._tree.prefix_len,
                dtype=self._dtype,
                device=self._device,
            )
        )
        self._tree.amask[..., : self._tree.prefix_len, : self._tree.prefix_len] = (
            _causal_mask
        )
        self._tree.amask[
            ..., self._tree.prefix_len : self._tree.end, : self._tree.prefix_len
        ] = 1.0

        # Gather KV cache via temporary buffer to fully avoid overlap corruption.
        accepted_dst = torch.arange(
            seq_indices.size(-1), device=self._device
        )
        proactive_src = torch.arange(
            proactive_tree_prefix_len, proactive_tree_end, device=self._device
        )
        proactive_dst = torch.arange(
            new_prefix_len,
            new_prefix_len + proactive_tree_end - proactive_tree_prefix_len,
            device=self._device,
        )

        all_src = torch.cat([seq_indices, proactive_src])
        all_dst = torch.cat([accepted_dst, proactive_dst])

        # Snapshot all needed KV before any writes
        kv = self._engine._past_key_values
        k_snap = kv.k_cache[:, 0, :, all_src, :].clone()
        v_snap = kv.v_cache[:, 0, :, all_src, :].clone()

        # Clear and write back
        max_dst = all_dst.max().item() + 1
        kv.k_cache[:, 0, :, :max_dst, :].zero_()
        kv.v_cache[:, 0, :, :max_dst, :].zero_()
        kv.k_cache[:, 0, :, all_dst, :] = k_snap
        kv.v_cache[:, 0, :, all_dst, :] = v_snap
        kv.k_cache[:, 0, :, max_dst:, :].zero_()
        kv.v_cache[:, 0, :, max_dst:, :].zero_()

    # ================================================================
    # Continuous Async Draft (SPECEDGE_PIPELINED=1)
    # ================================================================

    def _build_verify_request(self, req_idx: int, pipeline_token_id=None,
                              prefill: bool = False, prefix=None):
        """Preprocess tree and send verify request to server (non-blocking).

        Args:
            pipeline_token_id: If set, signals to server this is a pipeline-dependent
                request. Server will skip processing if its last bonus != this token.
            prefill: When True, server prefills KV from `prefix` before tree verify.
                Used by pipeline mode's first request (replaces baseline's
                _cycle(prefill=True) → _validate_tree path).
            prefix: Prompt string for server-side prefill (required when prefill=True).

        Returns (asyncio.Task, metadata_dict). Metadata contains cloned
        tensors needed to interpret the server result after tree is modified.
        """
        target_token_map_bool = (
            self._tree.status[: self._tree.end] >= self._tree.PROCESSED
        )
        target_token_map_bool[: self._tree.prefix_len] = False
        target_token_indices = torch.where(target_token_map_bool)[0]
        target_parent_indices = self._tree.parents[: self._tree.end][
            target_token_map_bool
        ]

        input_token_map_bool = target_token_map_bool.clone()
        if target_parent_indices.numel() > 0:
            input_token_map_bool[target_parent_indices] = True

        # Budget trim: ensure input doesn't exceed server's max beam size
        _target_size = self._max_n_beams + 1  # fixed size for all verify requests
        n_input = input_token_map_bool.sum().item()
        if n_input > _target_size:
            excess = n_input - _target_size
            drop_indices = (
                self._tree.logprobs[target_token_indices]
                .topk(k=excess, largest=False)
                .indices
            )
            drop_tree_indices = target_token_indices[drop_indices]
            target_token_map_bool[drop_tree_indices] = False
            input_token_map_bool[drop_tree_indices] = False
            target_token_indices = torch.where(target_token_map_bool)[0]
            target_parent_indices = self._tree.parents[: self._tree.end][
                target_token_map_bool
            ]

        # Build input tensors
        input_ids = self._tree.tokens[: self._tree.end][
            input_token_map_bool
        ].unsqueeze(0)
        position_ids = self._tree.positions[: self._tree.end][
            input_token_map_bool
        ].unsqueeze(0)
        cache_seq_indices = torch.where(input_token_map_bool)[0]
        attention_mask = self._tree.amask[..., cache_seq_indices, :]

        if self._verbose:
            self._logger.debug(
                "ASYNC: build_verify n_target=%d n_input=%d prefix=%d end=%d",
                target_token_indices.numel(), input_ids.size(-1),
                self._tree.prefix_len, self._tree.end,
            )

        # Clone metadata for later postprocess (tree will be modified by speculation)
        metadata = {
            "target_token_map_bool": target_token_map_bool.clone(),
            "target_token_indices": target_token_indices.clone(),
            "target_parent_indices": target_parent_indices.clone(),
            "input_token_map_bool": input_token_map_bool.clone(),
            "attention_mask": attention_mask.clone(),
            "orig_tokens": self._tree.tokens[: self._tree.end].clone(),
            "orig_prefix_len": self._tree.prefix_len,
            "orig_end": self._tree.end,
        }

        # Encode + build protobuf synchronously
        proto_request = self._validator.build_request(
            client_idx=self._client_idx,
            req_idx=req_idx,
            input_ids=input_ids,
            position_ids=position_ids,
            cache_seq_indices=cache_seq_indices,
            attention_mask=attention_mask,
            parent_indices=target_parent_indices,
            prefill=prefill,
            prefix=prefix,
            speculative_token_id=pipeline_token_id,
        )

        # Initiate gRPC call NOW (request goes on wire immediately, no await needed)
        call = self._validator.initiate_request(proto_request)

        # Task only awaits the response + decodes
        _n_input = input_ids.size(-1)
        async def _await_and_decode():
            resp = await call
            gap_corrected = None
            if resp.gap_total > 0 and resp.gap_corrected_id:
                from specedge.network.grpc import decode
                gap_corrected = decode(resp.gap_corrected_id, device=self._device, dtype=torch.long, shape=1)
            if resp.gap_total > 0:
                sel = torch.zeros(_n_input, dtype=torch.long, device=self._device)
            elif not resp.selection:
                sel = torch.tensor([], dtype=torch.long, device=self._device)
            else:
                from specedge.network.grpc import decode
                _actual_size = len(resp.selection) // 8  # int64 = 8 bytes
                if _actual_size != _n_input:
                    import logging
                    logging.getLogger("specedge").warning(
                        "SELECTION_MISMATCH: expected=%d actual=%d — treating as rejection", _n_input, _actual_size)
                    # Size mismatch = stale response from wrong tree → reject all
                    sel = torch.zeros(_n_input, dtype=torch.long, device=self._device)
                else:
                    sel = decode(resp.selection, device=self._device, dtype=torch.long, shape=_n_input)
            return (sel, resp.prefill, resp.server_e2e_ms, resp.gap_accepted,
                    resp.gap_total, gap_corrected, resp.speculative_verified, resp.speculative_selection)

        task = asyncio.create_task(_await_and_decode())

        return task, metadata

    def _process_verify_result(self, result, metadata):
        """Compute acceptance from server result using saved metadata.

        Returns (fresh_token_ids, bonus_token_id, n_accepted, best_seq_mask).
        Uses cloned metadata so this works even after tree was speculatively modified.
        """
        selection = result[0]
        server_e2e_ms = result[2]

        orig_end = metadata["orig_end"]
        orig_prefix_len = metadata["orig_prefix_len"]
        target_token_map_bool = metadata["target_token_map_bool"]
        target_token_indices = metadata["target_token_indices"]
        target_parent_indices = metadata["target_parent_indices"]
        input_token_map_bool = metadata["input_token_map_bool"]
        attention_mask = metadata["attention_mask"]
        orig_tokens = metadata["orig_tokens"]

        # Build interim token map (server's prediction at each position)
        interim_t = torch.ones(orig_end, dtype=torch.long, device=self._device)
        interim_t[input_token_map_bool[:orig_end]] = selection

        # Compare draft tokens vs server predictions at parent positions
        draft_token_choices = orig_tokens[target_token_map_bool[:orig_end]]
        target_token_choices = interim_t[target_parent_indices]
        accept_flags = draft_token_choices == target_token_choices

        accept_indices = target_token_indices[accept_flags]

        # Find best accepted sequence
        accept_mask = torch.zeros(orig_end, device=self._device)
        accept_mask[:orig_prefix_len] = 1
        accept_mask[accept_indices] = 1

        # attention_mask was built from cache_seq_indices slice — map back to orig_end
        # Rebuild full-size attention for best_seq computation
        cache_seq_indices = torch.where(input_token_map_bool[:orig_end])[0]
        n_input = cache_seq_indices.numel()
        full_attn = torch.zeros(
            n_input, orig_end, dtype=attention_mask.dtype, device=self._device
        )
        full_attn[:, :] = attention_mask[0, 0, :n_input, :orig_end]

        accepted_amask = full_attn * accept_mask.unsqueeze(0)
        mask_row_sums = full_attn.sum(dim=1).to(torch.long)
        seq_lengths = accepted_amask.sum(dim=1).to(torch.long)
        best_seq_idx = (mask_row_sums * (mask_row_sums == seq_lengths)).argmax()

        best_seq_mask = full_attn[best_seq_idx, :orig_end].to(torch.bool)

        # Extract fresh tokens from best sequence
        fresh_token_indices = (
            torch.where(best_seq_mask[orig_prefix_len:])[0] + orig_prefix_len
        )
        fresh_token_ids = orig_tokens[fresh_token_indices]

        # Bonus token: server's prediction at last accepted position
        last_accepted_idx = (
            fresh_token_indices[-1]
            if fresh_token_indices.numel() > 0
            else torch.tensor(orig_prefix_len - 1, device=self._device)
        )
        bonus_token = interim_t[last_accepted_idx].unsqueeze(0)

        n_accepted = fresh_token_ids.numel() + 1  # fresh + bonus

        # Update EMAs
        if self._adaptive_proactive:
            net = getattr(SpecExecClient, '_shared_network_overhead', 5.0)
            server_rtt_ms = server_e2e_ms + net
            if SpecExecClient._shared_ema_server_rtt is None:
                SpecExecClient._shared_ema_server_rtt = server_rtt_ms
            else:
                SpecExecClient._shared_ema_server_rtt = (
                    self._ema_alpha * server_rtt_ms
                    + (1 - self._ema_alpha) * SpecExecClient._shared_ema_server_rtt
                )

        return fresh_token_ids, bonus_token, n_accepted, server_e2e_ms

    def _speculative_accept(self):
        """Speculatively accept the best path through current tree.

        Reorders tree to predicted best path, marks last position as CANDIDATE
        for further drafting. Returns spec_info for later validation.
        """
        end = self._tree.end
        prefix_len = self._tree.prefix_len

        if end <= prefix_len:
            return {"predicted_fresh": torch.tensor([], device=self._device),
                    "predicted_bonus": None, "orig_prefix_len": prefix_len,
                    "orig_end": end}

        # Find best leaf (deepest with highest logprob)
        draft_positions = self._tree.positions[prefix_len:end]
        if draft_positions.numel() == 0:
            return {"predicted_fresh": torch.tensor([], device=self._device),
                    "predicted_bonus": None, "orig_prefix_len": prefix_len,
                    "orig_end": end}

        max_pos = draft_positions.max()
        deepest_mask = (draft_positions == max_pos)
        deepest_indices = torch.where(deepest_mask)[0] + prefix_len

        if deepest_indices.numel() > 1:
            best_idx = self._tree.logprobs[deepest_indices].argmax()
            best_leaf = deepest_indices[best_idx].item()
        else:
            best_leaf = deepest_indices[0].item()

        # Extract predicted fresh tokens
        seq_mask = self._tree.amask[0, 0, best_leaf, :end].to(torch.bool)
        fresh_indices = torch.where(seq_mask[prefix_len:])[0] + prefix_len
        predicted_fresh = self._tree.tokens[fresh_indices].clone()

        spec_info = {
            "predicted_fresh": predicted_fresh,
            "orig_prefix_len": prefix_len,
            "orig_end": end,
        }

        # Reorder tree to predicted path
        self._reorder_by_sequence(seq_mask)

        # Mark last position as CANDIDATE for grow_tree to process
        self._tree.status[self._tree.prefix_len - 1] = self._tree.CANDIDATE

        return spec_info

    def _check_speculation(self, spec_info, actual_fresh, actual_bonus):
        """Check if fill tree chain is still valid after server result.

        Compares bonus at the CORRECT text position:
        - Full acceptance (actual == predicted length): compare predicted_bonus vs actual_bonus
        - Partial acceptance (actual shorter): compare predicted token at actual's depth
          vs actual_bonus (both at the same text position)
        - Different branch (tokens diverge): break
        """
        if os.environ.get("SPECEDGE_NO_SPEC", "0") == "1":
            return False

        predicted_fresh = spec_info["predicted_fresh"]
        predicted_bonus = spec_info.get("predicted_bonus", None)
        if predicted_bonus is None:
            return False

        # Must have at least 1 accepted token — otherwise prefix doesn't advance
        if actual_fresh.numel() == 0:
            return False

        n_actual = actual_fresh.numel()
        n_predicted = predicted_fresh.numel()

        if n_actual == n_predicted:
            # Full acceptance: compare at same depth (original logic)
            fresh_match = (predicted_fresh == actual_fresh).all()
            bonus_match = (predicted_bonus.item() == actual_bonus[0].item())
            # Top-K fallback
            if not bonus_match:
                for i, extra in enumerate(spec_info.get("predicted_bonus_extras", [])):
                    if extra is not None and extra.item() == actual_bonus[0].item():
                        bonus_match = True
                        self._logger.info(
                            "SPEC_TOPK_MATCH: top-1 miss but top-%d hit! pred1=%d actual=%d n_acc=%d",
                            i + 2, predicted_bonus.item(), actual_bonus[0].item(),
                            n_actual + 1,
                        )
                        break
        elif n_actual < n_predicted:
            # Partial acceptance: server accepted fewer tokens than predicted.
            # Check if predicted path matches actual up to accepted depth.
            prefix_match = (predicted_fresh[:n_actual] == actual_fresh).all()
            if not prefix_match:
                # Different branches from the start → break
                if self._logger.isEnabledFor(20):
                    self._logger.info(
                        "SPEC_BRANCH_MISS: different branch. pred=%s actual=%s n_acc=%d",
                        predicted_fresh[:5].tolist(), actual_fresh[:5].tolist(),
                        n_actual + 1,
                    )
                return False
            # Same branch up to accepted depth. Rollback handles KV reset
            # (including bonus position) and tree state cleanup.
            if self._logger.isEnabledFor(20):
                _pred_at_depth = predicted_fresh[n_actual].item()
                self._logger.info(
                    "SPEC_PARTIAL_BREAK: %d/%d accepted, pred_next=%d actual_bonus=%d",
                    n_actual, n_predicted, _pred_at_depth, actual_bonus[0].item(),
                )
            return False
        else:
            # actual longer than predicted — shouldn't happen
            fresh_match = False
            bonus_match = False

        if not bonus_match:
            if self._logger.isEnabledFor(20):
                self._logger.info(
                    "SPEC_MISS: pred_bonus=%d actual_bonus=%d n_acc=%d full=%s",
                    predicted_bonus.item() if n_actual == n_predicted else predicted_fresh[min(n_actual, n_predicted - 1)].item(),
                    actual_bonus[0].item(),
                    n_actual + 1,
                    n_actual == n_predicted,
                )
            return False

        if not fresh_match:
            # SOFT_VALID: bonus matched but fresh path differs (different branch
            # or partial acceptance on correct branch). KV correction fixes
            # divergent positions.
            if self._verbose:
                self._logger.debug(
                    "SPEC_SOFT_VALID: fresh differ but bonus match → continue. "
                    "pred=%s actual=%s bonus=%d partial=%s",
                    predicted_fresh.tolist()[:5], actual_fresh.tolist()[:5],
                    actual_bonus[0].item(), n_actual < n_predicted,
                )
            return True

        return True

    def _rollback_speculation(self, spec_info, actual_fresh, actual_bonus):
        """Rollback tree to actual accepted state after failed speculation.

        Truncates tree to actual accepted prefix + bonus, reinitializes for
        next grow_tree. If KV diverges, re-forwards divergent tokens.
        """
        orig_prefix_len = spec_info["orig_prefix_len"]
        predicted_fresh = spec_info["predicted_fresh"]
        n_actual = actual_fresh.numel()

        # Find how many leading tokens of our speculation are correct
        n_match = 0
        for i in range(min(predicted_fresh.numel(), n_actual)):
            if predicted_fresh[i] == actual_fresh[i]:
                n_match += 1
            else:
                break

        # New tree state: [orig_prefix | actual_fresh | actual_bonus(CANDIDATE)]
        new_prefix_len = orig_prefix_len + n_actual + 1  # +1 for bonus

        # Write actual fresh tokens (they may differ from predicted after n_match)
        for i in range(n_match, n_actual):
            self._tree.tokens[orig_prefix_len + i] = actual_fresh[i]
            self._tree.positions[orig_prefix_len + i] = torch.tensor(
                orig_prefix_len + i, device=self._device
            )
            self._tree.parents[orig_prefix_len + i] = torch.tensor(
                orig_prefix_len + i - 1, device=self._device
            )

        # Write bonus token
        bonus_pos = orig_prefix_len + n_actual
        self._tree.tokens[bonus_pos] = actual_bonus[0]
        self._tree.positions[bonus_pos] = torch.tensor(bonus_pos, device=self._device)
        self._tree.parents[bonus_pos] = torch.tensor(bonus_pos - 1, device=self._device)

        # Set tree state: full prefix + bonus as CANDIDATE
        self._tree.prefix_len = new_prefix_len
        self._tree.end = new_prefix_len
        self._tree.status[:new_prefix_len - 1] = self._tree.PROMPT
        self._tree.status[new_prefix_len - 1] = self._tree.CANDIDATE
        self._tree.logprobs[new_prefix_len:].zero_()
        self._tree._data[:, new_prefix_len:].zero_()
        self._tree._init_attention_mask()

        # Engine KV: positions 0..orig_prefix_len+n_match-1 are correct.
        # Positions after that need re-forwarding for correct KV.
        valid_len = orig_prefix_len + n_match
        if valid_len < new_prefix_len - 1:
            # Forward divergent sequence (mini-prefill) to populate KV correctly.
            # These form a causal chain, so batch forward with causal mask works.
            fwd_start = valid_len
            fwd_end = new_prefix_len - 1  # exclude bonus (will be forwarded by grow_tree)
            n_fwd = fwd_end - fwd_start
            if n_fwd > 0:
                fwd_indices = torch.arange(fwd_start, fwd_end, device=self._device)
                fwd_input_ids = self._tree.tokens[fwd_indices].unsqueeze(0)
                fwd_position_ids = self._tree.positions[fwd_indices].unsqueeze(0)
                fwd_cache_seq = fwd_indices
                fwd_cache_batch = torch.zeros(
                    n_fwd, dtype=torch.long, device=self._device
                )
                fwd_attn = self._tree.amask[..., fwd_indices, :]

                self._engine.forward(
                    input_ids=fwd_input_ids,
                    position_ids=fwd_position_ids,
                    cache_batch_indices=fwd_cache_batch,
                    cache_seq_indices=fwd_cache_seq,
                    attention_mask=fwd_attn,
                )

        if self._verbose:
            self._logger.debug(
                "ASYNC: rollback spec failed. predicted=%d actual=%d match=%d "
                "new_prefix=%d valid_kv=%d fwd=%d",
                predicted_fresh.numel(), n_actual, n_match,
                new_prefix_len, valid_len,
                max(0, new_prefix_len - 1 - valid_len),
            )

    def _correct_kv_soft_valid(self, spec_info, actual_fresh, actual_bonus=None):
        """Correct engine KV cache after SOFT_VALID.

        Handles two cases:
        1. Full acceptance, different branch: fix divergent fresh tokens
        2. Partial acceptance, same branch: fix bonus position if predicted != actual

        spec_accept reordered KV to predicted path. Write actual tokens at
        divergent positions and re-forward to correct KV context.
        """
        orig_prefix_len = spec_info["orig_prefix_len"]
        predicted_fresh = spec_info["predicted_fresh"]
        n_actual = actual_fresh.numel()
        n_predicted = predicted_fresh.numel()

        # Find leading match length
        n_match = 0
        n_check = min(n_predicted, n_actual)
        for i in range(n_check):
            if predicted_fresh[i] == actual_fresh[i]:
                n_match += 1
            else:
                break

        # Collect all positions that need correction
        fwd_positions = []  # (tree_index, correct_token)

        # Case 1: divergent fresh tokens in overlapping range
        for i in range(n_match, n_check):
            fwd_positions.append((orig_prefix_len + i, actual_fresh[i]))

        # Case 2: partial acceptance — bonus position needs correction
        # If same branch (n_match == n_check == n_actual < n_predicted),
        # the bonus is at position orig_prefix_len + n_actual.
        # KV has predicted_fresh[n_actual], actual is actual_bonus.
        if (actual_bonus is not None and n_actual < n_predicted
                and n_match >= n_check):  # same branch (prefix fully matched)
            bonus_pos = orig_prefix_len + n_actual
            predicted_at_bonus = predicted_fresh[n_actual]
            actual_bonus_val = actual_bonus[0] if actual_bonus.dim() > 0 else actual_bonus
            if predicted_at_bonus != actual_bonus_val:
                fwd_positions.append((bonus_pos, actual_bonus_val))

        if not fwd_positions:
            return 0  # no correction needed

        # Write correct tokens and mini-prefill
        n_fwd = len(fwd_positions)
        fwd_indices = torch.tensor(
            [p[0] for p in fwd_positions], device=self._device
        )
        fwd_tokens = torch.stack(
            [p[1] if isinstance(p[1], torch.Tensor) else torch.tensor(p[1], device=self._device)
             for p in fwd_positions]
        )

        # Write actual tokens into tree
        for idx, tok in fwd_positions:
            self._tree.tokens[idx] = tok if isinstance(tok, torch.Tensor) else torch.tensor(tok, device=self._device)

        fwd_input_ids = fwd_tokens.unsqueeze(0)
        fwd_position_ids = self._tree.positions[fwd_indices].unsqueeze(0)
        fwd_cache_seq = fwd_indices
        fwd_cache_batch = torch.zeros(
            n_fwd, dtype=torch.long, device=self._device
        )
        fwd_attn = self._tree.amask[..., fwd_indices, :]

        self._engine.forward(
            input_ids=fwd_input_ids,
            position_ids=fwd_position_ids,
            cache_batch_indices=fwd_cache_batch,
            cache_seq_indices=fwd_cache_seq,
            attention_mask=fwd_attn,
        )

        self._logger.info(
            "KV_CORRECT: fix predicted=%d actual=%d match=%d fwd=%d partial=%s",
            n_predicted, n_actual, n_match, n_fwd, n_actual < n_predicted,
        )
        return n_fwd

    async def _generate_continuous_async(self, req_idx: int):
        """Interleaved async draft loop — GPU never idles.

        Flow: build → send → build_next → await result → send pre-built → build_next → ...
        Each result triggers immediate send of pre-built tree (zero draft latency on valid).
        Server gate protects KV when speculation chain breaks.
        """
        from collections import deque
        import math
        import time as _time

        pending = deque()  # (task, metadata, spec_info, epoch)
        epoch = 0
        eos_flag = False
        max_total = self._max_new_tokens + self._prefix_tokens.numel()
        step_idx = 1

        max_pipeline = int(os.environ.get("SPECEDGE_PIPELINE_DEPTH", "20"))
        _ema_build_time = None  # EMA of _build_send_spec time (ms)
        _ema_actual_rtt = None  # EMA of actual RTT (send to receive, ms)
        _adaptive_depth = max_pipeline  # start aggressive; done() check limits actual fill
        _t0 = _time.perf_counter()  # absolute reference for timeline
        _gate_skip_events = []  # [(abs_recv_ms, abs_sent_ms), ...] for timeline × marks
        _ema_accepted = None   # EMA of accepted tokens per step
        _adaptive_beam_len = self._max_beam_len  # dynamic beam length (1..5)
        _max_adaptive_beam = int(os.environ.get("SPECEDGE_MAX_ADAPTIVE_BEAM", "0"))  # 0=disabled (fixed beam from config)
        _break_beam = int(os.environ.get("SPECEDGE_BREAK_BEAM", "0"))  # 0=disabled; >0: use smaller beam after break
        _chain_max_beam = int(os.environ.get("SPECEDGE_CHAIN_MAX_BEAM", "0"))  # 0=disabled; >0: grow beam during valid chain
        _chain_grow_threshold = int(os.environ.get("SPECEDGE_CHAIN_GROW_THRESHOLD", "0"))  # below: +2, above: +1
        _chain_beam = self._max_beam_len  # current chain beam (starts at config default)

        # --- Jitter resilience (Approach B + C) ---
        _use_break_depth = os.environ.get("SPECEDGE_USE_BREAK_DEPTH", "1") == "1"  # Approach B
        _use_jitter_cap = os.environ.get("SPECEDGE_USE_JITTER_CAP", "1") == "1"    # Approach C
        _ema_break_rate = 0.5  # EMA of break rate (init conservative)
        _rtt_variance = 0.0   # EMA of RTT variance (for jitter detection)
        _rtt_std = 0.0        # sqrt of _rtt_variance
        _cov = 0.0            # coefficient of variation (std/mean)
        _depth_target = 1     # effective pipeline depth target

        async def _build_send_spec(gate_token=None, skip_post_grow=False,
                                   prefill=False, prefix=None):
            """Build verify request from current tree, send, spec_accept, grow next.

            skip_post_grow: skip the post-send spec_accept + grow_tree (used at
            bootstrap with depth=1 so first cycle behaves like baseline).
            prefill/prefix: forward to _build_verify_request for pipeline's
            first request (server prefills KV from prefix before tree verify).
            """
            nonlocal _ema_build_time, _adaptive_depth, _adaptive_beam_len, _chain_beam
            _bt0 = _time.perf_counter()
            task, metadata = self._build_verify_request(
                req_idx, pipeline_token_id=gate_token,
                prefill=prefill, prefix=prefix,
            )
            if prefill:
                metadata["_is_prefill"] = True
            _t_sent = _time.perf_counter()
            metadata["_send_time"] = _t_sent
            metadata["_send_abs"] = (_t_sent - _t0) * 1000  # ms from t0
            metadata["_build_ms"] = (_t_sent - _bt0) * 1000

            # Yield after send — if a result arrived, skip spec+grow (save 50ms)
            await asyncio.sleep(0)
            _skip_spec = os.environ.get("SPECEDGE_NO_SPEC", "0") == "1" or skip_post_grow
            _early_exit = (pending and pending[0][0].done())
            if _skip_spec or _early_exit:
                spec_info = {"predicted_fresh": torch.tensor([], device=self._device),
                             "predicted_bonus": None,
                             "orig_prefix_len": self._tree.prefix_len,
                             "orig_end": self._tree.end}
                metadata["_spec_ms"] = 0
                metadata["_grow_ms"] = 0
                # Ensure _last_predicted_bonus exists for downstream gate_token use
                if not hasattr(self, '_last_predicted_bonus') or self._last_predicted_bonus is None:
                    self._last_predicted_bonus = None
            else:
                _t_spec0 = _time.perf_counter()
                spec_info = self._speculative_accept()
                _t_spec1 = _time.perf_counter()
                metadata["_spec_ms"] = (_t_spec1 - _t_spec0) * 1000
                candidates = torch.where(
                    self._tree.status[:self._tree.end] == self._tree.CANDIDATE
                )[0]
                _t_grow0 = _time.perf_counter()
                if candidates.numel() > 0:
                    self._beam_len_override = _chain_beam if _chain_max_beam > 0 else _adaptive_beam_len
                    # Run grow_tree in executor so event loop stays responsive
                    # during GPU-heavy draft forward passes (GIL released by CUDA).
                    # This lets gRPC response callbacks fire → task.done() updates.
                    _loop = asyncio.get_event_loop()
                    # Preempt only on BREAK: peek at gate_bytes bonus vs predicted
                    # Must use the PENDING result's spec_info, not current fill's
                    _preempt_enabled = os.environ.get("SPECEDGE_PREEMPT", "1") == "1"
                    def _is_pending_break():
                        if not pending or not pending[0][0].done():
                            return False
                        _, _, _pend_spec, _ = pending[0]
                        _pred = _pend_spec.get("predicted_bonus")
                        if _pred is None:
                            return True  # no prediction → treat as break
                        try:
                            _res = pending[0][0].result()
                            _gb = _res[7] if len(_res) > 7 else b""
                            if len(_gb) >= 16:
                                import numpy as _np
                                _srv_bonus = int(_np.frombuffer(_gb[8:16], dtype=_np.int64)[0])
                                if _srv_bonus == int(_pred.item()):
                                    return False  # top-1 match, not a break
                                for _extra in _pend_spec.get("predicted_bonus_extras", []):
                                    if _extra is not None and _srv_bonus == int(_extra.item()):
                                        return False  # top-K match, not a break
                                return True  # no match = break
                        except Exception:
                            pass
                        return False
                    _grow_result = await _loop.run_in_executor(None, self._grow_tree, False, _is_pending_break if _preempt_enabled else None)
                    self._beam_len_override = None
                    metadata["_iter_wall_t"] = _grow_result.get("iter_wall_t", []) if _grow_result else []
                metadata["_grow_ms"] = (_time.perf_counter() - _t_grow0) * 1000
                self._find_predicted_bonus(spec_info)
            metadata["_bsg_end_abs"] = (_time.perf_counter() - _t0) * 1000
            _bt_ms = (_time.perf_counter() - _bt0) * 1000
            # Update EMA of build time
            if _ema_build_time is None:
                _ema_build_time = _bt_ms
            else:
                _ema_build_time = 0.5 * _bt_ms + 0.5 * _ema_build_time
            # Note: adaptive depth is updated in main loop using actual RTT EMA
            return task, metadata, spec_info

        # Pipeline prefill: engine.prefill on prompt + initial speculation tree
        # (depth=max_beam_len), then send verify with prefill=True so server
        # prefills its KV from `prefix` before tree verify.
        # _build_send_spec runs spec_accept + _grow_tree(False) for next fill
        # immediately after sending — fills overlap with the prefill RTT.
        _tg0 = _time.perf_counter()
        self._grow_tree(prefill=True)
        _initial_grow_ms = (_time.perf_counter() - _tg0) * 1000
        _abs_grow_start = (_tg0 - _t0) * 1000
        _boot_depth_override = int(os.environ.get("SPECEDGE_BOOT_DEPTH", "0"))
        _skip_first_post_grow = (_boot_depth_override == 1)
        task, meta, spec = await _build_send_spec(
            skip_post_grow=_skip_first_post_grow,
            prefill=True, prefix=self._prompt,
        )
        pending.append((task, meta, spec, epoch))
        self._result_logger.log({
            "client_idx": self._client_idx, "req_idx": req_idx,
            "step_idx": 0, "phase": "bootstrap",
            "target": {
                "phase": "bootstrap",
                "is_prefill": True,
                "abs_grow_start": _abs_grow_start,
                "abs_send_start": _abs_grow_start,
                "initial_grow_ms": _initial_grow_ms,
                "abs_tree_sent": meta.get("_send_abs", 0),
                "abs_bsg_end": meta.get("_bsg_end_abs", 0),
                "build_ms": meta.get("_build_ms", 0),
                "spec_ms": meta.get("_spec_ms", 0),
                "grow_ms": meta.get("_grow_ms", 0),
                "gate_token": False,
            },
        })
        _bootstrap_count = 1
        _boot_depth = min(max_pipeline, _adaptive_depth,
                         max(2, int(1.0 / max(_ema_break_rate, 0.1))) if _use_break_depth else max_pipeline)
        # Optional override: set SPECEDGE_BOOT_DEPTH to limit bootstrap fill (e.g., 1 = no pre-fill)
        _boot_depth_override = int(os.environ.get("SPECEDGE_BOOT_DEPTH", "0"))
        if _boot_depth_override > 0:
            _boot_depth = _boot_depth_override
        for _ in range(_boot_depth - 1):
            await asyncio.sleep(0)  # yield to receive responses
            if pending[0][0].done():
                break  # result arrived — process it before building more
            task, meta, spec = await _build_send_spec(
                gate_token=self._last_predicted_bonus
            )
            pending.append((task, meta, spec, epoch))
            _bootstrap_count += 1
            self._result_logger.log({
                "client_idx": self._client_idx, "req_idx": req_idx,
                "step_idx": 0, "phase": "bootstrap",
                "target": {
                    "phase": "bootstrap", "abs_tree_sent": meta.get("_send_abs", 0),
                    "abs_bsg_end": meta.get("_bsg_end_abs", 0),
                    "build_ms": meta.get("_build_ms", 0),
                    "spec_ms": meta.get("_spec_ms", 0),
                    "grow_ms": meta.get("_grow_ms", 0),
                    "gate_token": True,
                },
            })
        self._logger.info("BOOTSTRAP: sent %d trees", _bootstrap_count)

        # Main loop
        while self._prefix_tokens.numel() < max_total and not eos_flag:
            if not pending:
                break

            # Await oldest result
            task, meta, spec, task_epoch = pending[0]
            result = await task
            pending.popleft()
            # Measure actual RTT (send → receive wall time)
            _recv_time = _time.perf_counter()
            _recv_abs = (_recv_time - _t0) * 1000  # ms from t0
            _send_time = meta.get("_send_time", _recv_time)
            _actual_rtt_ms = (_recv_time - _send_time) * 1000
            if _actual_rtt_ms > 0 and _actual_rtt_ms < 10000:  # sanity
                if _ema_actual_rtt is None:
                    _ema_actual_rtt = _actual_rtt_ms
                else:
                    _ema_actual_rtt = 0.5 * _actual_rtt_ms + 0.5 * _ema_actual_rtt
                # Track RTT variance for jitter detection (Approach C)
                _rtt_diff = _actual_rtt_ms - _ema_actual_rtt
                _rtt_variance = 0.1 * (_rtt_diff ** 2) + 0.9 * _rtt_variance
                _rtt_std = math.sqrt(_rtt_variance)
                _cov = _rtt_std / max(_ema_actual_rtt, 1)

                # Update adaptive depth using actual RTT
                if _ema_build_time and _ema_build_time > 0:
                    _adaptive_depth = max(1, math.ceil(_ema_actual_rtt / _ema_build_time))

            # Discard stale
            if task_epoch < epoch:
                _gate_skip_events.append((_recv_abs, meta.get("_send_abs", 0)))
                continue

            # Gate (empty response from server — tree_1 was skipped by server)
            if result[0].numel() == 0:
                _gate_skip_events.append((_recv_abs, meta.get("_send_abs", 0)))
                self._logger.debug("ASYNC: gate skip at abs=%.0f (sent=%.0f)", _recv_abs, meta.get("_send_abs", 0))
                epoch += 1
                # Reset tree to confirmed prefix, rebuild pipeline
                _c = self._prefix_tokens.numel()
                self._tree.prefix_len = _c
                self._tree.end = _c
                self._tree.status[:_c] = self._tree.PROMPT
                if _c > 0:
                    self._tree.status[_c - 1] = self._tree.CANDIDATE
                self._tree._init_attention_mask()
                # Rebuild full pipeline
                if not eos_flag and self._prefix_tokens.numel() < max_total:
                    self._beam_len_override = _chain_beam if _chain_max_beam > 0 else _adaptive_beam_len
                    self._grow_tree(prefill=False)
                    self._beam_len_override = None
                    task, meta, spec = await _build_send_spec()
                    pending.append((task, meta, spec, epoch))
                    _cur = 1
                    _eff = min(max_pipeline, _adaptive_depth,
                               max(2, int(1.0 / max(_ema_break_rate, 0.1))) if _use_break_depth else max_pipeline,
                               max(2, int(3 / (1 + _cov * 2))) if (_use_jitter_cap and _cov > 0.1) else max_pipeline)
                    while _cur < _eff and not eos_flag and self._prefix_tokens.numel() < max_total:
                        await asyncio.sleep(0)  # yield to receive responses
                        if pending and pending[0][0].done():
                            break  # result arrived
                        task, meta, spec = await _build_send_spec(
                            gate_token=self._last_predicted_bonus
                        )
                        pending.append((task, meta, spec, epoch))
                        _cur += 1
                continue

            # Process result
            _t_process0 = _time.perf_counter()
            _process_start_abs = (_t_process0 - _t0) * 1000
            actual_fresh, bonus_token, n_accepted, server_e2e_ms = (
                self._process_verify_result(result, meta)
            )

            # Extract server's actual gate data from response (16 bytes: [last_fresh, bonus])
            _srv_gate_bytes = result[7] if len(result) > 7 else b""
            if _srv_gate_bytes and len(_srv_gate_bytes) >= 16:
                self._server_reported_bonus = _srv_gate_bytes[:16]
            elif _srv_gate_bytes and len(_srv_gate_bytes) >= 8:
                self._server_reported_bonus = _srv_gate_bytes[:8]

            speculation_valid = self._check_speculation(spec, actual_fresh, bonus_token)
            _t_process1 = _time.perf_counter()
            _process_ms = (_t_process1 - _t_process0) * 1000

            # Update accepted tokens EMA → adaptive beam length
            # Asymmetric: shrink instantly, grow by +1
            if _ema_accepted is None:
                _ema_accepted = float(n_accepted)
            else:
                _ema_accepted = 0.5 * n_accepted + 0.5 * _ema_accepted
            if _max_adaptive_beam > 0:
                if n_accepted < _adaptive_beam_len:
                    _adaptive_beam_len = max(1, n_accepted)  # instant shrink
                elif _ema_accepted > _adaptive_beam_len + 0.5:
                    _adaptive_beam_len = min(_max_adaptive_beam, _adaptive_beam_len + 1)  # slow grow

            _t_rollback_ms = 0
            _kv_corr_ms = 0
            _kv_corr_n = 0
            if speculation_valid:
                output_tokens = torch.cat([actual_fresh, bonus_token], dim=0)
                # Skip tokens already in prefix (overlap from previous step's bonus)
                _already_confirmed = self._prefix_tokens.numel() - spec.get("orig_prefix_len", self._prefix_tokens.numel())
                if _already_confirmed > 0:
                    output_tokens = output_tokens[_already_confirmed:]
                n_accepted = output_tokens.numel()

                # KV correction: if spec_accept picked a different path than
                # the server (SOFT_VALID), the engine KV cache has wrong context.
                _pred_fresh = spec.get("predicted_fresh")
                if (_pred_fresh is not None and _pred_fresh.numel() > 0 and
                        actual_fresh.numel() > 0):
                    _fresh_match = (_pred_fresh.numel() == actual_fresh.numel() and
                                    (_pred_fresh == actual_fresh).all())
                    if not _fresh_match:
                        _t_kv0 = _time.perf_counter()
                        _kv_corr_n = self._correct_kv_soft_valid(spec, actual_fresh, bonus_token)
                        _kv_corr_ms = (_time.perf_counter() - _t_kv0) * 1000
            else:
                output_tokens = torch.cat([actual_fresh, bonus_token], dim=0)
                _already_confirmed = self._prefix_tokens.numel() - spec.get("orig_prefix_len", self._prefix_tokens.numel())
                if _already_confirmed > 0:
                    output_tokens = output_tokens[_already_confirmed:]
                n_accepted = output_tokens.numel()
                epoch += 1
                _t_rb0 = _time.perf_counter()
                self._rollback_speculation(spec, actual_fresh, bonus_token)
                _t_rollback_ms = (_time.perf_counter() - _t_rb0) * 1000
                pending.clear()

            # Update break rate EMA (Approach B)
            _ema_break_rate = 0.1 * (0.0 if speculation_valid else 1.0) + 0.9 * _ema_break_rate

            # Chain-aware dynamic beam: grow on valid, reset on break
            if _chain_max_beam > 0:
                if speculation_valid:
                    _step = 2 if _chain_beam < _chain_grow_threshold else 1
                    _chain_beam = min(_chain_beam + _step, _chain_max_beam)
                else:
                    _chain_beam = _break_beam if _break_beam > 0 else self._max_beam_len

            # Output tokens
            _pre_len = self._prefix_tokens.numel()
            _tree_plen = self._tree.prefix_len
            if self._verbose:
                self._logger.debug("OUTPUT: pre_prefix=%d tree_prefix=%d output_len=%d valid=%s n_accepted=%d",
                                  _pre_len, _tree_plen, output_tokens.numel(), speculation_valid, n_accepted)
                if output_tokens.numel() > 0:
                    self._logger.debug("OUTPUT_TOKENS: first=%d last=%d", output_tokens[0].item(), output_tokens[-1].item())
            self._prefix_tokens = torch.cat(
                [self._prefix_tokens, output_tokens.unsqueeze(0)], dim=-1
            )
            # Sync tree.prefix_len — only when tree is BEHIND prefix (not in pipeline chain)
            _c = self._prefix_tokens.numel()
            if self._tree.prefix_len < _c and _c <= self._tree.end:
                self._tree.prefix_len = _c

            # EOS check
            eos_positions = (output_tokens == self._tokenizer.eos_token_id).nonzero()
            if eos_positions.numel() > 0:
                eos_idx = eos_positions[0, 0].item()
                trim = output_tokens.numel() - eos_idx - 1
                if trim > 0:
                    self._prefix_tokens = self._prefix_tokens[:, :-trim]
                eos_flag = True

            # Send next trees — always use chain-end prediction (server is ahead of client)
            _gate_tok = self._last_predicted_bonus
            _t_send0 = _time.perf_counter()
            _send_phase_start_abs = (_t_send0 - _t0) * 1000

            _first_tree_meta = None
            _fill_count = 0
            _depth_target = 1  # updated below if fill trees are sent
            _grow_fresh_ms = 0
            if not eos_flag and self._prefix_tokens.numel() < max_total:
                if not speculation_valid:
                    # Break: grow fresh tree from confirmed prefix
                    # Use smaller beam after break for faster recovery
                    _t_grow_fresh0 = _time.perf_counter()
                    _break_bl = _chain_beam if _chain_max_beam > 0 else (_break_beam if _break_beam > 0 else _adaptive_beam_len)
                    self._beam_len_override = _break_bl
                    self._grow_tree(prefill=False)
                    self._beam_len_override = None
                    _grow_fresh_ms = (_time.perf_counter() - _t_grow_fresh0) * 1000
                    # Reset chain beam to default after grow_fresh — fills use full beam immediately
                    if _chain_max_beam > 0:
                        _chain_beam = self._max_beam_len
                    if self._verbose:
                        self._logger.debug("BREAK_TIMING: recv_abs=%.0f rollback=%.1fms grow_fresh=%.1fms total_before_send=%.1fms",
                                          _recv_abs, _t_rollback_ms, _grow_fresh_ms,
                                          (_time.perf_counter() - _recv_time) * 1000)

                # Send first tree: server-reported gate (accurate) or no gate (after break)
                _gate = _gate_tok if speculation_valid else None
                task, meta, spec = await _build_send_spec(gate_token=_gate)
                pending.append((task, meta, spec, epoch))
                _first_tree_meta = meta
                if not speculation_valid:
                    if self._verbose:
                        self._logger.debug("BREAK_SENT: fresh_tree_abs=%.0f (%.1fms after recv)",
                                          (_time.perf_counter() - _t0) * 1000,
                                          (_time.perf_counter() - _recv_time) * 1000)

                # Fill speculation chain to target depth (all trees use predicted gate)
                # Approach B: cap depth by break rate (fewer fills when breaks are frequent)
                # min=2: always allow 1 fill (overlaps build with RTT). Only cap deep fills.
                _break_aware_depth = max(2, int(1.0 / max(_ema_break_rate, 0.1))) if _use_break_depth else max_pipeline
                # Approach C: cap depth by RTT variance (fewer fills under jitter)
                _jitter_cap = max(2, int(3 / (1 + _cov * 2))) if (_use_jitter_cap and _cov > 0.1) else max_pipeline
                _depth_target = min(max_pipeline, _adaptive_depth, _break_aware_depth, _jitter_cap)
                _cur_pending = sum(1 for *_, e in pending if e == epoch)
                while _cur_pending < _depth_target and not eos_flag and self._prefix_tokens.numel() < max_total:
                    await asyncio.sleep(0)
                    if pending and pending[0][0].done():
                        break
                    task, meta, spec = await _build_send_spec(
                        gate_token=self._last_predicted_bonus
                    )
                    pending.append((task, meta, spec, epoch))
                    _cur_pending += 1
                    _fill_count += 1
                    await asyncio.sleep(0)
                    if pending and pending[0][0].done():
                        break

            # Log with detailed timing (absolute + relative)
            _t_log_abs = (_time.perf_counter() - _t0) * 1000
            _t_send_fill_ms = (_time.perf_counter() - _t_send0) * 1000
            self._result_logger.log({
                "client_idx": self._client_idx, "req_idx": req_idx,
                "step_idx": step_idx,
                "draft": {"forward": [], "end_to_end": 0},
                "target": {
                    "client_preprocess": 0, "client_wait": 0,
                    "client_postprocess": 0, "end_to_end": 0,
                    "prefill": 0, "proactive": False, "prev_proactive": False,
                    "proactive_depth_reduction": 0, "server_e2e_ms": server_e2e_ms,
                    "phase": "async", "speculation_valid": speculation_valid,
                    "adaptive_depth": _adaptive_depth,
                    "adaptive_beam_len": _adaptive_beam_len,
                    "chain_beam": _chain_beam if _chain_max_beam > 0 else None,
                    "ema_build_ms": _ema_build_time,
                    "ema_actual_rtt_ms": _ema_actual_rtt,
                    "rtt_std_ms": round(_rtt_std, 1),
                    "ema_break_rate": round(_ema_break_rate, 3),
                    "depth_target": _depth_target,
                    "ema_accepted": _ema_accepted,
                    "actual_rtt_ms": _actual_rtt_ms,
                    "process_ms": _process_ms,
                    "rollback_ms": _t_rollback_ms,
                    "kv_corr_ms": _kv_corr_ms,
                    "kv_corr_n": _kv_corr_n,
                    "send_fill_ms": _t_send_fill_ms,
                    "fill_count": _fill_count,
                    "break_beam": _break_beam if (not speculation_valid and _break_beam > 0) else None,
                    "build_ms": meta.get("_build_ms", 0),
                    "spec_ms": meta.get("_spec_ms", 0),
                    "grow_ms": meta.get("_grow_ms", 0),
                    "iter_wall_t": meta.get("_iter_wall_t", []),
                    "abs_recv": _recv_abs,
                    "abs_process_start": _process_start_abs,
                    "abs_send_start": _send_phase_start_abs,
                    "grow_fresh_ms": _grow_fresh_ms if not speculation_valid else 0,
                    "abs_tree_sent": (_first_tree_meta or meta).get("_send_abs", 0),
                    "abs_bsg_end": (_first_tree_meta or meta).get("_bsg_end_abs", 0),
                    "abs_log": _t_log_abs,
                    "gate_skips": _gate_skip_events.copy(),
                },
                "num_accepted_tokens": n_accepted,
            })
            _gate_skip_events.clear()
            step_idx += 1

        # On EOS: drop pending refs without awaiting. Server chain_reject path
        # returns near-instantly (no forward), and the receiver task still
        # set_result()s into orphan futures held by _resp_futures.
        if not eos_flag:
            for task, _, _, _ in pending:
                try:
                    await asyncio.wait_for(task, timeout=10.0)
                except Exception:
                    pass
        pending.clear()

        self._logger.info("ASYNC: finished req_idx=%d, steps=%d, eos=%s", req_idx, step_idx, eos_flag)

    def _find_predicted_bonus(self, spec_info):
        """Find and store predicted bonus (top-K) from speculative tree."""
        _max_bonus_k = int(os.environ.get("SPECEDGE_BONUS_K", "2"))
        spec_prefix = self._tree.prefix_len
        depth1_mask = (self._tree.parents[spec_prefix:self._tree.end] == spec_prefix - 1)
        if depth1_mask.any():
            child_indices = torch.where(depth1_mask)[0] + spec_prefix
            logprobs = self._tree.logprobs[child_indices]
            k = min(_max_bonus_k, child_indices.numel())
            topk_lp, topk_local = logprobs.topk(k)
            topk_children = child_indices[topk_local]

            # Primary bonus = top-1
            spec_info["predicted_bonus"] = self._tree.tokens[topk_children[0]].clone()
            # Additional bonus candidates
            spec_info["predicted_bonus_extras"] = [
                self._tree.tokens[topk_children[i]].clone() for i in range(1, k)
            ]

            # Approach A: store confidence for gate decision
            # top1_logprob: higher (closer to 0) = more confident
            # margin: gap between top-1 and top-2 (larger = more confident)
            self._spec_confidence = topk_lp[0].item()
            self._spec_margin = (topk_lp[0] - topk_lp[1]).item() if k >= 2 else 10.0

            # Mark all top-K children as CANDIDATE so _grow_tree grows all branches
            for child in topk_children:
                self._tree.status[child] = self._tree.CANDIDATE

            # Gate token: pack (last_fresh, bonus1, ..., bonusK) for server gate check
            predicted_fresh = spec_info.get("predicted_fresh")
            last_fresh = predicted_fresh[-1].item() if predicted_fresh is not None and predicted_fresh.numel() > 0 else 0
            import numpy as np
            gate_arr = [last_fresh] + [self._tree.tokens[topk_children[i]].item() for i in range(k)]
            # Pad to at least 3 elements for backward compat (24 bytes min)
            while len(gate_arr) < 3:
                gate_arr.append(0)
            self._last_predicted_bonus = np.array(gate_arr, dtype=np.int64).tobytes()
        else:
            spec_info["predicted_bonus"] = None
            spec_info["predicted_bonus_extras"] = []
            self._last_predicted_bonus = None
            self._spec_confidence = -10.0
            self._spec_margin = 0.0

    # ------------------------------------------------------------------
    # CARROT router additions (only invoked when router is enabled).
    # These methods do not run on the existing generate() path.
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def do_prefill(self):
        """Prefill the draft model with the current prefix and capture
        next-token logits. Idempotent. Used to overlap with router."""
        if self._prefill_done:
            return

        self._logger.debug("Performing draft model prefill (router path)")
        end = self._tree.end
        elapsed_ms = 0.0

        if end > 1:
            prefill_indices = torch.arange(end - 1, device=self._device)
            prefill_input_ids = self._tree.tokens[prefill_indices].unsqueeze(0)
            prefill_position_ids = self._tree.positions[prefill_indices].unsqueeze(0)
            prefill_attention_mask = self._tree.amask[..., prefill_indices, :]
            with util.Timing(device=self._device, mode="sync") as prefill_t:
                self._engine.prefill(
                    input_ids=prefill_input_ids,
                    position_ids=prefill_position_ids,
                    batch_idx=0,
                    cache_seq_indices=prefill_indices,
                    attention_mask=prefill_attention_mask,
                )
            elapsed_ms += prefill_t.elapsed

        last_idx = torch.tensor([end - 1], device=self._device)
        input_ids = self._tree.tokens[last_idx].unsqueeze(0)
        position_ids = self._tree.positions[last_idx].unsqueeze(0)
        cache_batch_idx = torch.zeros(1, dtype=torch.long, device=self._device)
        attn_mask = self._tree.amask[..., last_idx, :]
        with util.Timing(device=self._device, mode="sync") as fwd_t:
            logits = self._engine.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_idx,
                cache_seq_indices=last_idx,
                attention_mask=attn_mask,
            )
        elapsed_ms += fwd_t.elapsed

        self._prefill_logits = logits
        self._prefill_elapsed = elapsed_ms
        self._prefill_done = True
        self._logger.debug(
            "Draft prefill complete (%.1f ms)", self._prefill_elapsed
        )

    def set_router_result(self, elapsed_ms: float, score=None, pure_router_ms: float | None = None):
        """Record router latency + (optional) score for logging.

        `elapsed_ms` is the wall time of the prefill+router block (max of
        the two when they overlap, sum when they serialize on the GPU).
        `pure_router_ms` is the wall time of the router.route() call alone,
        or None/0.0 when no router actually ran (forced-decision mode)."""
        self._router_elapsed = elapsed_ms
        self._router_pure_elapsed = pure_router_ms
        self._router_score = score

    @torch.inference_mode()
    def extend_prefix(self, suffix_token_ids: torch.Tensor, suffix_text: str):
        """Append tokens to the already-prefilled prompt and incrementally
        prefill them. Used by the CARROT router to switch from the bare
        (thinking-ready) chat template to the no-think template: prefill
        the bare form concurrently with routing, then append
        ``<think>\\n\\n</think>\\n\\n`` here if the router picks a
        non-thinking decision."""
        if not self._prefill_done:
            raise RuntimeError("extend_prefix requires do_prefill() to have run")

        suffix = suffix_token_ids.to(self._device).view(1, -1)
        n_new = int(suffix.shape[1])
        if n_new == 0:
            return

        tree = self._tree
        old_end = tree.end
        new_end = old_end + n_new
        if new_end > tree._max_len:
            raise ValueError(
                f"suffix overflow tree (end={new_end} > max={tree._max_len})"
            )

        # Re-classify the previous last token (was CANDIDATE) as PROMPT;
        # the suffix's last token becomes the new CANDIDATE.
        tree.status[old_end - 1] = tree.PROMPT
        tree.tokens[old_end:new_end] = suffix.view(-1)
        tree.positions[old_end:new_end] = torch.arange(
            old_end, new_end, device=self._device
        )
        tree.parents[old_end:new_end] = torch.arange(
            old_end - 1, new_end - 1, device=self._device
        )
        tree.status[old_end : new_end - 1] = tree.PROMPT
        tree.status[new_end - 1] = tree.CANDIDATE

        # Causal mask for new rows over [0..new_end):
        # row i (token at pos old_end+i) attends to columns [0..old_end+i].
        ones = torch.ones((n_new, new_end), dtype=self._dtype, device=self._device)
        tree.amask[..., old_end:new_end, :new_end] = torch.tril(
            ones, diagonal=old_end
        )

        tree.end = new_end
        tree.prefix_len = new_end

        elapsed_ms = 0.0

        if n_new > 1:
            pre_idx = torch.arange(old_end, new_end - 1, device=self._device)
            pre_ids = tree.tokens[pre_idx].unsqueeze(0)
            pre_pos = tree.positions[pre_idx].unsqueeze(0)
            pre_mask = tree.amask[..., pre_idx, :]
            with util.Timing(device=self._device, mode="sync") as prefill_t:
                self._engine.prefill(
                    input_ids=pre_ids,
                    position_ids=pre_pos,
                    batch_idx=0,
                    cache_seq_indices=pre_idx,
                    attention_mask=pre_mask,
                )
            elapsed_ms += prefill_t.elapsed

        last_idx = torch.tensor([new_end - 1], device=self._device)
        input_ids = tree.tokens[last_idx].unsqueeze(0)
        position_ids = tree.positions[last_idx].unsqueeze(0)
        cache_batch_idx = torch.zeros(1, dtype=torch.long, device=self._device)
        attn_mask = tree.amask[..., last_idx, :]
        with util.Timing(device=self._device, mode="sync") as fwd_t:
            logits = self._engine.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_idx,
                cache_seq_indices=last_idx,
                attention_mask=attn_mask,
            )
        elapsed_ms += fwd_t.elapsed

        self._prefill_logits = logits
        self._prefill_elapsed += elapsed_ms

        # Keep prompt/prefix bookkeeping aligned with the extended state so
        # the target server and logging see the full no-think prompt.
        self._prefix_tokens = torch.cat([self._prefix_tokens, suffix], dim=-1)
        self._num_original_tokens = self._prefix_tokens.numel()
        self._prompt = (self._prompt or "") + suffix_text
        tree._prefix_tokens = self._prefix_tokens

        self._logger.debug(
            "Extended prefix by %d tokens (incremental prefill %.1f ms, total %.1f ms)",
            n_new, elapsed_ms, self._prefill_elapsed,
        )

    @torch.inference_mode()
    async def generate_edge_only(self, req_idx: int):
        """Generate using only the draft model autoregressively (router path)."""
        self._logger.info("Generating sequence (edge-only) req_idx=%d", req_idx)

        util.set_seed(config.seed)

        stop_strings = ["Question:", "</s>", "<|im_end|>"]
        eos_flag = False
        stop_string_flag = False

        if not self._prefill_done:
            self.do_prefill()

        prefill_len = self._prefix_tokens.size(-1)
        logits = self._prefill_logits
        cur_pos = prefill_len - 1

        next_token_id = torch.argmax(logits[0, -1, :], dim=-1).unsqueeze(0)
        generated_ids = [int(next_token_id.item())]
        cur_pos += 1
        n_generated = 1
        self._n_edge_only_tokens += 1
        step_forward_times = []

        while (
            n_generated < self._max_new_tokens
            and not eos_flag
            and not stop_string_flag
            and cur_pos < self._engine.max_len - 1
        ):
            input_ids_step = next_token_id.unsqueeze(0)
            position_ids_step = torch.tensor(
                [[cur_pos]], device=self._device
            )
            cache_seq_idx = torch.tensor([cur_pos], device=self._device)
            cache_batch_idx = torch.tensor([0], device=self._device)

            attn_mask = torch.zeros(
                1, 1, 1, self._engine.max_len,
                dtype=self._dtype,
                device=self._device,
            )
            attn_mask[..., : cur_pos + 1] = 1.0

            with util.Timing(device=self._device, mode="sync") as t:
                logits = self._engine.forward(
                    input_ids=input_ids_step,
                    position_ids=position_ids_step,
                    cache_batch_indices=cache_batch_idx,
                    cache_seq_indices=cache_seq_idx,
                    attention_mask=attn_mask,
                )

            step_forward_times.append(t.elapsed)

            next_token_id = torch.argmax(logits[0, -1, :], dim=-1).unsqueeze(0)
            generated_ids.append(int(next_token_id.item()))
            cur_pos += 1
            n_generated += 1
            self._n_edge_only_tokens += 1

            if next_token_id.item() == self._tokenizer.eos_token_id:
                eos_flag = True

            if not eos_flag and n_generated % 10 == 0:
                lookback_window = min(n_generated, self._max_budget + 20)
                tail_ids = generated_ids[-lookback_window:]
                tail_text = self._tokenizer.decode(
                    tail_ids, skip_special_tokens=False
                )
                for stop_str in stop_strings:
                    if stop_str in tail_text:
                        self._logger.debug("Stop string '%s' found.", stop_str)
                        stop_string_flag = True
                        break

        generated_tensor = torch.tensor(
            generated_ids, device=self._device
        ).unsqueeze(0)
        self._prefix_tokens = torch.cat(
            [self._prefix_tokens, generated_tensor], dim=-1
        )

        if eos_flag:
            self._logger.debug("EOS token found.")
        elif stop_string_flag:
            self._logger.debug("Stop string found.")
        else:
            self._logger.debug("Max new tokens reached.")

        generated_tokens = self._prefix_tokens[0, self._num_original_tokens:]
        generated_text = self._tokenizer.decode(
            generated_tokens, skip_special_tokens=True
        )
        self._logger.info(
            "Finished generating sequence (edge-only) req_idx=%d", req_idx
        )
        self._logger.info("Generated sequence: \n%s", generated_text)

        log_entry = {
            "client_idx": self._client_idx,
            "req_idx": req_idx,
            "routing_mode": "edge_only",
            "prefill_time": self._prefill_elapsed,
            "router_time": self._router_elapsed,
            "router_pure_time": self._router_pure_elapsed,
            "prompt_tokens": int(self._num_original_tokens),
            "edge_only": {
                "n_generated": n_generated,
                "forward_times": step_forward_times,
            },
        }
        if self._router_score is not None:
            log_entry["router_score"] = self._router_score
        self._result_logger.log(log_entry)

        req_summary = {
            "type": "request_summary",
            "client_idx": self._client_idx,
            "req_idx": req_idx,
            "total_steps": n_generated,
            "generated_text": generated_text,
            "switched_to_edge": True,
            "offload_mode": "router_edge_only",
            "routing_mode": "edge_only",
        }
        accuracy = util.score_benchmark_answer(req_idx, generated_text)
        if accuracy is not None:
            req_summary["accuracy"] = accuracy
        self._result_logger.log(req_summary)

    async def generate_with_router(self, req_idx: int):
        """Speculative-decoding entry point for router-routed requests.

        ``do_prefill`` + (optional) ``extend_prefix`` populated the engine's
        KV cache and ``_prefill_logits`` for the (possibly suffix-extended)
        prefix. We rebuild the tree to match the final prefix tokens but
        preserve engine state and ``_prefill_done`` so generate()'s warmup
        path skips the redundant edge prefill (see _process_candidates)."""
        self._tree = Tree(
            prefix_tokens=self._prefix_tokens,
            device=self._device,
            dtype=self._dtype,
            max_len=self._engine.max_len,
        )
        self._num_original_tokens = self._prefix_tokens.numel()
        if self._proactive_client is not None:
            self._proactive_client._tree = self._tree
        await self.generate(req_idx)
