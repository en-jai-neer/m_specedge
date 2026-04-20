import numpy as np
import torch

import log
import util
from config import SpecEdgeClientConfig as config
from specedge.engine.graph import GraphEngine
from specedge.tree import Tree


class SpecExecProactiveDraft:
    def __init__(self, tree: Tree, engine: GraphEngine, max_len: int) -> None:
        self._logger = log.get_logger()
        self._engine = engine
        self._tree = tree

        # configuration
        self._device = config.device
        self._dtype = config.dtype

        self._max_n_beams = config.proactive_max_n_beams
        self._max_beam_len = config.proactive_max_beam_len
        self._max_branch_width = config.proactive_max_branch_width
        self._max_budget = config.proactive_max_budget
        self._confidence_threshold = config.proactive_confidence_threshold
        self._max_depth_reduction = config.proactive_max_depth_reduction
        self._depth_reduction_mode = config.proactive_depth_reduction_mode
        self._multi_child_limit = config.proactive_multi_child_limit

        # FIXME: remove hard-coded value
        self._max_len = max_len

        # Separated proactive tree storage
        self._saved_data = None

    @torch.inference_mode()
    def draft(self, time_budget=None):
        """
        Expand tree from the best bonus token candidate.

        Args:
            time_budget: Optional time budget in milliseconds. If set,
                growth loop stops when next iteration would exceed budget.
        """
        import time as _time
        draft_start = _time.perf_counter()

        kv = self._engine._past_key_values

        _leaf_t0 = _time.perf_counter()
        best_token_idx, best_token_id, depth_reduction = (
            self._get_best_bonus_token_candidate()
        )
        _leaf_t1 = _time.perf_counter()
        leaf_fwd_cost = (_leaf_t1 - _leaf_t0) * 1000
        self._logger.debug("LEAF_FWD: %.1fms", leaf_fwd_cost)

        if best_token_idx is None or best_token_id is None:
            self._logger.debug("No candidate token found.")
            return None, None, None, None, 0, 0, None

        prev_tree_end = self._tree.end
        prev_tree_prefix_len = self._tree.prefix_len

        self._tree.prefix_len = self._tree.end

        # add best candidate token to tree
        first_node_idx = self._tree.end
        self._tree.add(
            token_ids=best_token_id,
            token_positions=self._tree.positions[best_token_idx] + 1,
            parent_indices=torch.tensor([best_token_idx], device=self._device),
            logprobs=torch.tensor(0.0, device=self._device),
            token_status=self._tree.POST_CANDIDATE,
        )

        # If cached logits available (from leaf forward in
        # _get_best_bonus_token_candidate), skip first forward pass.
        # Copy KV from original child position to proactive position.
        growth_start = 0
        if self._cached_child_logits is not None:
            self._tree.status[first_node_idx] = self._tree.POST_PROCESSED

            # Copy KV (zero_tail=False to preserve main tree)
            self._engine.gather(
                self._cached_child_tree_idx.unsqueeze(0),
                torch.tensor([first_node_idx], device=self._device),
                zero_tail=False,
            )

            token_ids, token_positions, parent_indices, beam_scores = (
                self._get_next_beams(
                    self._cached_child_logits.unsqueeze(0),
                    torch.tensor([first_node_idx], device=self._device),
                    self._tree.positions[first_node_idx].unsqueeze(0),
                    self._tree.logprobs[first_node_idx].unsqueeze(0),
                    min_children=self._max_branch_width,  # ensure wide first depth
                )
            )

            if token_ids.size(-1) > 0:
                self._tree.add(
                    token_ids=token_ids,
                    token_positions=token_positions,
                    parent_indices=parent_indices,
                    logprobs=beam_scores,
                    token_status=self._tree.POST_CANDIDATE,
                )

            growth_start = 1
            self._cached_child_logits = None

        # grow tree from the best bonus token candidate
        # When cached logits skip a forward, allow 1 extra growth iteration
        # so total tree depth matches non-cached case for same time budget.
        effective_max = self._max_beam_len + growth_start
        iteration_costs = []
        actual_depth = growth_start  # levels grown so far (cached counts as 1)
        for idx in range(growth_start, effective_max):
            # Time-budget check: will this iteration exceed budget?
            # Always allow at least 1 growth iteration (min_depth=1) to ensure
            # proactive tree has candidates for next step.
            if time_budget is not None and iteration_costs:
                elapsed = (_time.perf_counter() - draft_start) * 1000
                est_next = sum(iteration_costs) / len(iteration_costs)
                if elapsed + est_next > time_budget:
                    self._logger.debug(
                        "Time budget: elapsed=%.1fms + est=%.1fms > budget=%.1fms, stop at depth %d",
                        elapsed, est_next, time_budget, actual_depth,
                    )
                    break

            iter_start = _time.perf_counter()
            self._logger.debug(
                "Growing tree proactively: %d / %d", idx + 1, self._max_beam_len
            )
            logits, parent_indices, parent_scores, parent_positions = (
                self._process_candidates()
            )

            token_ids, token_positions, parent_indices, beam_scores = (
                self._get_next_beams(
                    logits, parent_indices, parent_positions, parent_scores
                )
            )

            iteration_costs.append((_time.perf_counter() - iter_start) * 1000)

            if token_ids.size(-1) == 0:
                break

            self._tree.add(
                token_ids=token_ids,
                token_positions=token_positions,
                parent_indices=parent_indices,
                logprobs=beam_scores,
                token_status=self._tree.POST_CANDIDATE,
            )
            actual_depth = idx + 1

        pro_start = prev_tree_end  # proactive tree starts here
        pro_end = self._tree.end

        _t0 = _time.perf_counter()

        # Extract proactive data to separate storage
        self._saved_data = {
            "tokens": self._tree.tokens[pro_start:pro_end].clone(),
            "positions": self._tree.positions[pro_start:pro_end].clone(),
            "parents": self._tree.parents[pro_start:pro_end].clone(),
            "status": self._tree.status[pro_start:pro_end].clone(),
            "logprobs": self._tree.logprobs[pro_start:pro_end].clone(),
            "amask": self._tree.amask[..., pro_start:pro_end, :pro_end].clone(),
            "k_cache": kv.k_cache[:, 0, :, pro_start:pro_end, :].clone(),
            "v_cache": kv.v_cache[:, 0, :, pro_start:pro_end, :].clone(),
            "pro_start": pro_start,
            "pro_end": pro_end,
            "prefix_len": self._tree.prefix_len,
        }

        _t1 = _time.perf_counter()

        # Clean tree — remove proactive data so main tree is unaffected
        self._tree.tokens[pro_start:pro_end].zero_()
        self._tree._data[:, pro_start:pro_end].zero_()
        self._tree.status[pro_start:pro_end].zero_()
        self._tree.logprobs[pro_start:pro_end].zero_()
        kv.k_cache[:, 0, :, pro_start:pro_end, :].zero_()
        kv.v_cache[:, 0, :, pro_start:pro_end, :].zero_()

        _t2 = _time.perf_counter()
        self._logger.debug(
            "SAVE_CLEAN: nodes=%d save=%.1fms clean=%.1fms total=%.1fms",
            pro_end - pro_start, (_t1-_t0)*1000, (_t2-_t1)*1000, (_t2-_t0)*1000,
        )

        # Restore tree state
        self._tree.prefix_len = prev_tree_prefix_len
        self._tree.end = prev_tree_end

        avg_fwd_cost = (sum(iteration_costs) / len(iteration_costs)) if iteration_costs else None
        return best_token_idx, best_token_id, self._saved_data["prefix_len"], pro_end, depth_reduction, actual_depth, avg_fwd_cost

    def _draft_multi_child(
        self, anchor_idx, depth_reduction, prev_tree_end, prev_tree_prefix_len,
    ):
        """
        Multi-child depth reduction: copy ALL existing children at the
        target depth into the proactive tree, then grow from all of them.
        """
        child_indices = self._multi_child_indices

        # Limit children count if configured
        if self._multi_child_limit is not None:
            max_children = min(child_indices.numel(), self._multi_child_limit)
            if child_indices.numel() > max_children:
                topk = self._tree.logprobs[child_indices].topk(
                    k=max_children, sorted=False
                ).indices
                child_indices = child_indices[topk]

        n_children = child_indices.numel()

        self._logger.debug(
            "Multi-child proactive: copying %d children (from %d)",
            n_children, self._multi_child_indices.numel(),
        )

        # Copy all children into proactive tree section
        first_node_idx = self._tree.end
        self._tree.add(
            token_ids=self._tree.tokens[child_indices],
            token_positions=self._tree.positions[child_indices],
            parent_indices=torch.full(
                (n_children,), anchor_idx, dtype=torch.long, device=self._device
            ),
            logprobs=self._tree.logprobs[child_indices],
            token_status=self._tree.POST_CANDIDATE,
        )

        # Copy KV for all children from original positions to proactive positions
        proactive_positions = torch.arange(
            first_node_idx, first_node_idx + n_children, device=self._device
        )
        self._engine.gather(child_indices, proactive_positions)

        # If we have cached logits for ALL children, skip the first
        # forward pass. Otherwise let _process_candidates handle them.
        growth_start = 0
        if (
            self._cached_child_logits is not None
            and self._cached_child_logits.size(0) == n_children
        ):
            self._tree.status[
                first_node_idx : first_node_idx + n_children
            ] = self._tree.POST_PROCESSED

            token_ids, token_positions, parent_indices, beam_scores = (
                self._get_next_beams(
                    self._cached_child_logits,
                    proactive_positions,
                    self._tree.positions[proactive_positions],
                    self._tree.logprobs[proactive_positions],
                )
            )

            if token_ids.size(-1) > 0:
                self._tree.add(
                    token_ids=token_ids,
                    token_positions=token_positions,
                    parent_indices=parent_indices,
                    logprobs=beam_scores,
                    token_status=self._tree.POST_CANDIDATE,
                )

            growth_start = 1

        self._cached_child_logits = None
        self._cached_child_tree_idx = None

        # Grow tree further
        for idx in range(growth_start, self._max_beam_len):
            self._logger.debug(
                "Growing tree proactively (multi): %d / %d",
                idx + 1, self._max_beam_len,
            )
            logits, parent_indices, parent_scores, parent_positions = (
                self._process_candidates()
            )

            token_ids, token_positions, parent_indices, beam_scores = (
                self._get_next_beams(
                    logits, parent_indices, parent_positions, parent_scores
                )
            )

            if token_ids.size(-1) == 0:
                break

            self._tree.add(
                token_ids=token_ids,
                token_positions=token_positions,
                parent_indices=parent_indices,
                logprobs=beam_scores,
                token_status=self._tree.POST_CANDIDATE,
            )

        prefix_len = self._tree.prefix_len
        tree_end = self._tree.end

        self._tree.prefix_len = prev_tree_prefix_len
        self._tree.end = prev_tree_end

        # Save multi-child tokens for match check in _validate_tree.
        # _multi_child_indices still points to original tree positions.
        self._multi_child_tokens = self._tree.tokens[child_indices].clone()

        best_child_local = self._tree.logprobs[child_indices].argmax()
        best_token_id = self._tree.tokens[child_indices[best_child_local]]

        return anchor_idx, best_token_id, prefix_len, tree_end, depth_reduction

    def _get_best_bonus_token_candidate(self):
        """
        Get the best bonus token candidate to generate extra draft tree.

        If a confidence threshold is set and the best leaf candidate's
        accumulated logprob is below it, falls back to a shallower anchor:
        picks a depth-1 node and reuses one of its existing children
        (already in the root tree) as the extra token — no extra forward pass.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, int]: best token index, token id,
            and depth reduction (0 = no fallback, 1 = fell back one level, etc.)
        """

        TOP_K_TOKENS = 1024

        self._logger.debug("Getting best bonus token candidate...")
        input_indices = self._get_leaves_nodes()

        if input_indices.numel() == 0:
            self._logger.debug("No candidate token found.")
            return None, None, 0

        input_ids = self._tree.tokens[input_indices].unsqueeze(0)
        position_ids = self._tree.positions[input_indices].unsqueeze(0)
        attention_mask = self._tree.amask[..., input_indices, :]

        cache_seq_indices = input_indices
        cache_batch_indices = torch.full_like(
            cache_seq_indices, 0, dtype=torch.long, device=self._device
        )

        logits = self._engine.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_batch_indices=cache_batch_indices,
            cache_seq_indices=cache_seq_indices,
            attention_mask=attention_mask,
        )

        beam_scores = self._tree.logprobs[input_indices]

        logits = logits[0, -input_indices.size(-1) :, :]
        logprobs = torch.log_softmax(logits, dim=-1)
        logprobs = logprobs.topk(
            k=TOP_K_TOKENS, dim=-1, sorted=False
        )  # choose top 1024 tokens in the beam
        logprob_ids = logprobs.indices.flatten()
        accumulate_logprobs = (
            beam_scores.unsqueeze(-1) + np.log(0.95) + logprobs.values
        ).flatten()

        best_score, best_beam_idx = accumulate_logprobs.max(dim=0)
        best_token_idx = input_indices[best_beam_idx // TOP_K_TOKENS]
        best_token_id = logprob_ids[best_beam_idx]

        # If confidence is below threshold, fall back to a shallower anchor
        # by reusing existing tree nodes (no extra forward pass).
        depth_reduction = 0
        self._cached_child_logits = None
        self._cached_child_tree_idx = None
        self._multi_child_indices = None
        self._multi_child_tokens = None
        if (
            self._confidence_threshold is not None
            and best_score.item() < self._confidence_threshold
        ):
            best_depth = (
                self._tree.positions[best_token_idx]
                - (self._tree.prefix_len - 1)
            ).item()

            # Cascading fallback: go shallower one level at a time,
            # stopping when confidence is above threshold or max reduction.
            max_reduction = min(self._max_depth_reduction, best_depth - 1)
            for r in range(1, max_reduction + 1):
                target_depth = best_depth - r
                if target_depth < 1:
                    break

                if self._depth_reduction_mode == "multi":
                    result = self._pick_all_existing_children(target_depth)
                    if result[0] is None:
                        break
                    parent_idx, child_tokens, child_idxs, child_parents = result
                    best_token_idx = parent_idx
                    best_token_id = child_tokens[0]  # for compat, not used in multi
                    self._multi_child_indices = child_idxs
                    depth_reduction = r

                    # Cache logits for ALL children that are leaves
                    cached_logits_list = []
                    cached_idx_list = []
                    for ci in child_idxs:
                        pos = (input_indices == ci).nonzero(as_tuple=True)[0]
                        if pos.numel() > 0:
                            cached_logits_list.append(logits[pos[0]])
                            cached_idx_list.append(ci)
                    if cached_logits_list:
                        self._cached_child_logits = torch.stack(cached_logits_list)
                        self._cached_child_tree_idx = torch.stack(cached_idx_list)
                    break  # multi mode doesn't cascade further
                else:
                    shallow_idx, shallow_id, shallow_child_idx = (
                        self._pick_best_existing_child(target_depth)
                    )
                    if shallow_idx is None:
                        break

                    best_token_idx = shallow_idx
                    best_token_id = shallow_id
                    depth_reduction = r

                self._logger.debug(
                    "Confidence below threshold %.3f at depth %d, "
                    "fell back to depth %d (reduction=%d, mode=%s)",
                    self._confidence_threshold,
                    best_depth, target_depth, r, self._depth_reduction_mode,
                )

                if self._depth_reduction_mode == "single":
                    # Cache logits for single child
                    child_in_leaves = (
                        input_indices == shallow_child_idx
                    ).nonzero(as_tuple=True)[0]
                    self._logger.debug(
                        "CACHE_CHECK: child_idx=%s in_leaves=%d n_input=%d child_status=%d",
                        shallow_child_idx, child_in_leaves.numel(),
                        input_indices.numel(),
                        self._tree.status[shallow_child_idx].item(),
                    )
                    if child_in_leaves.numel() > 0:
                        self._cached_child_logits = logits[
                            child_in_leaves[0]
                        ]
                        self._cached_child_tree_idx = shallow_child_idx

                    child_logprob = self._tree.logprobs[
                        shallow_child_idx
                    ].item()
                    if child_logprob >= self._confidence_threshold:
                        break

        return best_token_idx, best_token_id, depth_reduction

    def _pick_best_existing_child(self, anchor_depth, leaf_indices=None):
        """
        Pick the best (parent, child) pair from existing tree nodes,
        where parent is at anchor_depth and child is at anchor_depth+1.

        Uses accumulated logprobs already stored in the tree — no forward pass.

        Args:
            anchor_depth: Depth of the parent node (relative to prefix).
            leaf_indices: If provided, only consider children that are in this
                set (for cached logits compatibility).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            (parent_idx, child_token_id, child_idx),
            or (None, None, None) if no valid pair exists.
        """
        child_depth = anchor_depth + 1
        child_position = (self._tree.prefix_len - 1) + child_depth

        # Find all nodes at child_depth
        tree_range = torch.arange(
            self._tree.prefix_len, self._tree.end, device=self._device
        )
        child_mask = self._tree.positions[tree_range] == child_position
        child_indices = tree_range[child_mask]

        # Filter to only children in leaf_indices (if provided)
        if leaf_indices is not None:
            in_leaves = torch.isin(child_indices, leaf_indices)
            child_indices = child_indices[in_leaves]

        if child_indices.numel() == 0:
            return None, None, None

        # Pick the child with the best accumulated logprob
        child_logprobs = self._tree.logprobs[child_indices]
        best_child_local = child_logprobs.argmax()
        best_child_idx = child_indices[best_child_local]

        # The anchor (parent) is the parent of this child
        best_parent_idx = self._tree.parents[best_child_idx]
        best_child_token_id = self._tree.tokens[best_child_idx]

        return best_parent_idx, best_child_token_id, best_child_idx

    def _pick_all_existing_children(self, anchor_depth):
        """
        Pick ALL existing children at anchor_depth+1 and their best parent
        at anchor_depth. Used in multi-child depth reduction mode.

        Args:
            anchor_depth: Depth of the parent node (relative to prefix).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            (best_parent_idx, child_token_ids, child_indices, child_parent_indices),
            or (None, None, None, None) if no valid children exist.
        """
        child_depth = anchor_depth + 1
        child_position = (self._tree.prefix_len - 1) + child_depth

        tree_range = torch.arange(
            self._tree.prefix_len, self._tree.end, device=self._device
        )
        child_mask = self._tree.positions[tree_range] == child_position
        child_indices = tree_range[child_mask]

        if child_indices.numel() == 0:
            return None, None, None, None

        child_token_ids = self._tree.tokens[child_indices]
        child_parent_indices = self._tree.parents[child_indices]

        # Best parent = the one with the most children (most likely on accepted path)
        # Or simply: the parent of the best child
        child_logprobs = self._tree.logprobs[child_indices]
        best_child_local = child_logprobs.argmax()
        best_parent_idx = child_parent_indices[best_child_local]

        return best_parent_idx, child_token_ids, child_indices, child_parent_indices

    def _get_leaves_nodes(self):
        """
        Get leave nodes' indices from draft tree.

        Returns:
            torch.Tensor: leave nodes' indices
        """

        # get unique parent indices (only within active tree range)
        parent_indices = torch.unique(
            self._tree.parents[self._tree.prefix_len : self._tree.end]
        )

        # mask for tokens that are not parents
        candidate_leaf_mask = ~torch.isin(
            torch.arange(self._tree.prefix_len, self._tree.end, device=self._device),
            parent_indices,
        )

        if candidate_leaf_mask.sum() > self._max_n_beams:
            candidate_leaf_indices = torch.where(candidate_leaf_mask)[0]
            topk_indices = (
                self._tree.logprobs[candidate_leaf_indices]
                .topk(k=self._max_n_beams, sorted=False)
                .indices
            )
            return candidate_leaf_indices[topk_indices]
        else:
            # mask for prefix tokens
            leaf_mask = torch.concat(
                [
                    torch.zeros(self._tree.prefix_len, device=self._device),
                    candidate_leaf_mask,
                ]
            ).to(torch.bool)

            return torch.nonzero(leaf_mask, as_tuple=True)[0]

    def _process_candidates(self):
        """
        Process candidates from continuous draft tree.
        """

        candidate_indices = torch.where(self._tree.status == self._tree.POST_CANDIDATE)[
            0
        ]

        if candidate_indices.numel() > self._max_n_beams:
            accumulated_logprobs = self._tree.logprobs[candidate_indices]
            in_budget_indices = accumulated_logprobs.topk(
                k=self._max_n_beams, sorted=False
            ).indices
            candidate_indices = candidate_indices[in_budget_indices]
            candidate_indices, _ = candidate_indices.sort()

        input_ids = self._tree.tokens[candidate_indices].unsqueeze(0)
        position_ids = self._tree.positions[candidate_indices].unsqueeze(0)
        attention_mask = self._tree.amask[..., candidate_indices, :]

        cache_seq_indices = candidate_indices
        cache_batch_indices = torch.full_like(
            cache_seq_indices, 0, dtype=torch.long, device=self._device
        )

        logits = self._engine.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_batch_indices=cache_batch_indices,
            cache_seq_indices=cache_seq_indices,
            attention_mask=util.invert_mask(attention_mask),
        )

        self._tree.status[candidate_indices] = self._tree.POST_PROCESSED
        beam_scores = self._tree.logprobs[candidate_indices]
        beam_positions = self._tree.positions[candidate_indices]

        return (logits, candidate_indices, beam_scores, beam_positions)

    def _get_next_beams(
        self,
        logits: torch.Tensor,
        beam_indices: torch.Tensor,
        beam_positions: torch.Tensor,
        beam_scores: torch.Tensor,
        min_children: int = 0,
    ):
        DECAY_FACTOR = np.log(0.95)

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
        sorted_incoming_probs = flat_incoming_probs.sort(descending=True)
        flat_sorted_logprobs = sorted_incoming_probs.values
        flat_sorted_indices = sorted_incoming_probs.indices

        joint_probs = torch.concat(
            [
                self._tree.logprobs[self._tree.prefix_len : self._tree.end],
                flat_sorted_logprobs,
            ]
        )  # existing beams + new beams for finding threshold

        if (
            joint_probs.size(-1) > self._max_budget
            or joint_probs.size(-1) + (self._tree.end - self._tree.prefix_len)
            > self._max_len
        ):
            # Keep at least min_children from the new beams
            effective_budget = max(self._max_budget, min_children)
            min_joint_prob = joint_probs.topk(
                k=min(effective_budget, joint_probs.size(-1)), sorted=False, dim=-1
            ).values.min()

            flat_best_mask = torch.where(flat_sorted_logprobs >= min_joint_prob)[0]
            # Guarantee min_children even if below threshold
            if flat_best_mask.size(0) < min_children and min_children > 0:
                flat_best_mask = torch.arange(
                    min(min_children, flat_sorted_logprobs.size(0)),
                    device=logits.device,
                )
            flat_best_probs = flat_sorted_logprobs[flat_best_mask]
            flat_best_indices = flat_sorted_indices[flat_best_mask]
            best_children_token_ids = flat_incoming_ids[flat_best_indices]

            if flat_best_indices.size(-1) + self._tree.end > self._max_len:
                raise NotImplementedError("Implement trim budget")

        else:
            flat_best_probs = flat_sorted_logprobs
            flat_best_indices = flat_sorted_indices
            best_children_token_ids = flat_incoming_ids[flat_best_indices]

        best_hypo_ids = flat_best_indices // self._max_branch_width
        best_beam_indices = beam_indices[best_hypo_ids]
        best_children_positions = beam_positions[best_hypo_ids] + 1

        return (
            best_children_token_ids,
            best_children_positions,
            best_beam_indices,
            flat_best_probs,
        )
