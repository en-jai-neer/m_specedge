from typing import Callable

import torch

import log
import util
from model.cache import KVCache


class GraphEngine:
    _warmup_iters = 3

    def __init__(
        self, model, max_len: int, max_n_beams: int, capture_only: bool = False,
        use_cuda_graph: bool = True,
    ) -> None:
        self._logger = log.get_logger()

        self.max_len = max_len
        self._max_n_beams = max_n_beams
        self._use_cuda_graph = use_cuda_graph

        self._model = model
        self._device = self._model.device
        self._dtype = self._model.dtype
        self._config = self._model.config

        self._past_key_values = KVCache(
            config=self._config,
            batch_size=1,
            max_n_beams=self._max_n_beams,
            max_len=self.max_len,
            device=self._device,
            dtype=self._dtype,
        )
        self._mempool = torch.cuda.graphs.graph_pool_handle()

        self._replays: dict[int, Callable] = {}
        if self._use_cuda_graph:
            self._capture_graphs(capture_only)
        else:
            self._logger.info("CUDA graph disabled")

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache_batch_indices: torch.Tensor,
        cache_seq_indices: torch.Tensor,
        attention_mask: torch.Tensor,
    ):
        num_beams = input_ids.size(1)
        attention_mask = util.invert_mask(attention_mask)

        _replay = self._replays.get(num_beams)

        if _replay is not None:
            return _replay(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
            )
        else:
            self._logger.debug("Falling back to non-graph execution")
            tmp_seq_indices = self._past_key_values.seq_indices
            self._past_key_values.seq_indices = tmp_seq_indices[:num_beams]
            logits = self._model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
                past_key_values=self._past_key_values,
            )[0]
            self._past_key_values.seq_indices = tmp_seq_indices
            return logits

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        batch_idx: int,
        cache_seq_indices: torch.Tensor,
        attention_mask: torch.Tensor,
    ):
        attention_mask = util.invert_mask(attention_mask)

        cache_batch_indices = torch.zeros(
            (input_ids.size(-1),), dtype=torch.long, device=self._device
        )

        with self._past_key_values.prefill_context(input_ids.size(-1), batch_idx):
            self._model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
                past_key_values=self._past_key_values,
            )

    def _capture_graphs(self, capture_only: bool = False):
        """Captures CUDA graphs for different numbers of beams.

        Depending on the `capture_only` flag, this method captures graphs for
        either all beam sizes from 1 to `_max_n_beams` or just the graph for
        `_max_n_beams` (if `capture_only` is True and `_max_n_beams > 1`).
        Each captured graph is stored in the `_replays` dictionary, keyed by the
        number of beams. The process involves warming up the model and then
        capturing the forward pass with static tensors. Finally, the KV cache
        is cleared.

        Args:
            capture_only: If True and `_max_n_beams > 1`, only captures
                          the graph for the maximum number of beams.
                          Otherwise, captures graphs for all beam sizes
                          from 1 to `_max_n_beams`. Defaults to False.
        """
        self._logger.debug("Capturing graph")

        if capture_only and self._max_n_beams > 1:
            self._replays[self._max_n_beams] = self._capture_graph(self._max_n_beams)
        else:
            for num_beams in range(1, self._max_n_beams + 1):
                self._replays[num_beams] = self._capture_graph(num_beams)
        self._past_key_values.clear()

    @torch.inference_mode()
    def _capture_graph(self, num_beam: int):
        static_input_ids = torch.zeros(
            (1, num_beam), dtype=torch.long, device=self._device
        )
        static_position_ids = torch.zeros(
            (1, num_beam), dtype=torch.long, device=self._device
        )
        static_cache_batch_indices = torch.full(
            (num_beam,), 0, dtype=torch.long, device=self._device
        )
        static_cache_seq_indices = torch.zeros(
            (num_beam,), dtype=torch.long, device=self._device
        )
        static_attention_mask = torch.zeros(
            (1, 1, num_beam, self.max_len),
            dtype=self._dtype,
            device=self._device,
        )

        with torch.cuda.device(self._device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())

            tmp_seq_indices = self._past_key_values.seq_indices
            self._past_key_values.seq_indices = tmp_seq_indices[:num_beam]

            with torch.cuda.stream(stream):  # type: ignore
                for _ in range(3):
                    self._model.forward(
                        input_ids=static_input_ids,
                        position_ids=static_position_ids,
                        cache_batch_indices=static_cache_batch_indices,
                        cache_seq_indices=static_cache_seq_indices,
                        attention_mask=static_attention_mask,
                        past_key_values=self._past_key_values,
                    )

                stream.synchronize()

            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()

            with torch.cuda.graph(graph, stream=stream, pool=self._mempool):
                static_logits, _ = self._model.forward(
                    input_ids=static_input_ids,
                    position_ids=static_position_ids,
                    cache_batch_indices=static_cache_batch_indices,
                    cache_seq_indices=static_cache_seq_indices,
                    attention_mask=static_attention_mask,
                    past_key_values=self._past_key_values,
                )

            def replay(
                input_ids: torch.Tensor,
                position_ids: torch.Tensor,
                cache_batch_indices: torch.Tensor,
                cache_seq_indices: torch.Tensor,
                attention_mask: torch.Tensor,
            ):
                static_input_ids.copy_(input_ids)
                static_position_ids.copy_(position_ids)
                static_cache_batch_indices.copy_(cache_batch_indices)
                static_cache_seq_indices.copy_(cache_seq_indices)
                static_attention_mask.copy_(attention_mask)
                graph.replay()

                return static_logits.clone()

            self._past_key_values.seq_indices = tmp_seq_indices

            return replay

    def gather(self, src_indices: torch.Tensor, dest_indices: torch.Tensor, zero_tail: bool = True):
        self._past_key_values.gather(0, src_indices, dest_indices, zero_tail=zero_tail)

    def reset(self):
        self._past_key_values.clear()


class BatchGraphEngine:
    _warmup_iters = 3

    def __init__(
        self,
        model,
        max_len: int,
        max_batch_size: int,
        max_n_beams: int,
        use_cuda_graph: bool = True,
    ) -> None:
        self._logger = log.get_logger()

        self.max_len = max_len
        self.max_batch_size = max_batch_size
        self._max_n_beams = max_n_beams
        self._use_cuda_graphs = use_cuda_graph

        self._model = model
        self._device = self._model.device
        self._dtype = self._model.dtype
        self._config = self._model.config

        # Allocate KV cache large enough for gap token EXTEND (max gap=20)
        self._gap_headroom = 20
        self._past_key_values = KVCache(
            config=self._config,
            max_n_beams=self._max_n_beams + self._gap_headroom,
            max_len=self.max_len,
            device=self._device,
            dtype=self._dtype,
            batch_size=self.max_batch_size,
        )
        self._mempool = torch.cuda.graphs.graph_pool_handle()

        self._replays: dict[int, dict[int, Callable]] = {}

        if self._use_cuda_graphs:
            with torch.cuda.device(self._device):
                self._capture_graphs()

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache_batch_indices: torch.Tensor,
        cache_seq_indices: torch.Tensor,
        attention_mask: torch.Tensor,
    ):
        batch_size, num_beams = input_ids.shape
        attention_mask = util.invert_mask(attention_mask)

        # Find smallest captured graph >= num_beams
        _replay = None
        _graph_beams = num_beams
        if self._use_cuda_graphs and batch_size in self._replays:
            graphs = self._replays[batch_size]
            _replay = graphs.get(num_beams)
            if _replay is None:
                for size in sorted(graphs.keys()):
                    if size >= num_beams:
                        _replay = graphs[size]
                        _graph_beams = size
                        break

        if _replay is not None:
            self._logger.info("Using graph: actual=%d, graph=%d", num_beams, _graph_beams)
            # Pad input if needed
            if _graph_beams > num_beams:
                pad = _graph_beams - num_beams
                input_ids = torch.nn.functional.pad(input_ids, (0, pad))
                position_ids = torch.nn.functional.pad(position_ids, (0, pad))
                cache_batch_indices = torch.nn.functional.pad(cache_batch_indices, (0, pad * batch_size))
                # Pad cache_seq to safe position (max_len-1) to avoid
                # corrupting KV cache at position 0
                cache_seq_indices = torch.nn.functional.pad(
                    cache_seq_indices, (0, pad * batch_size),
                    value=self.max_len - 1,
                )
                attention_mask = torch.nn.functional.pad(attention_mask, (0, 0, 0, pad))

            result = _replay(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
            )
            return result[:, :num_beams, :] if _graph_beams > num_beams else result
        else:
            return self._model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
                past_key_values=self._past_key_values,
            )[0]

    def _capture_graphs(self, capture_only: bool = False):
        self._logger.debug("Capturing graphs for multiple beam sizes")

        self._replays[self.max_batch_size] = {}

        beam_sizes = set()
        n = self._max_n_beams
        while n >= 4:
            beam_sizes.add(n)
            n = (n + 1) // 2
        beam_sizes.add(self._max_n_beams)

        # Additional sizes for gap token EXTEND (Phase A→B return).
        # When edge returns to server, gap tokens are prepended to the
        # verification tree, requiring a larger graph.
        for gap in [10, 20]:
            beam_sizes.add(self._max_n_beams + gap)

        for num_beams in sorted(beam_sizes):
            self._logger.info("Capturing graph for beam_size=%d", num_beams)
            self._replays[self.max_batch_size][num_beams] = self._capture_graph(
                self.max_batch_size, num_beams
            )
            self._past_key_values.clear()

    @torch.inference_mode()
    def _capture_graph(self, batch_size: int, num_beam: int):
        # Static tensors are created with max_batch_size
        static_input_ids = torch.zeros(
            (batch_size, num_beam), dtype=torch.long, device=self._device
        )
        static_position_ids = torch.zeros(
            (batch_size, num_beam), dtype=torch.long, device=self._device
        )
        # Assuming cache_position is flattened (batch_size * num_beam)
        static_cache_batch_indices = torch.arange(
            batch_size, device=self._device
        ).repeat_interleave(num_beam)
        static_cache_seq_indices = torch.zeros(
            (batch_size * num_beam,), dtype=torch.long, device=self._device
        )
        static_attention_mask = torch.zeros(
            (batch_size, 1, num_beam, self.max_len),
            dtype=self._dtype,
            device=self._device,
        )

        with torch.cuda.device(self._device):
            stream = torch.cuda.Stream(device=self._device)
            stream.wait_stream(torch.cuda.current_stream(device=self._device))

            with torch.cuda.stream(stream):  # type: ignore
                for _ in range(self._warmup_iters):
                    self._model.forward(
                        input_ids=static_input_ids,
                        position_ids=static_position_ids,
                        cache_batch_indices=static_cache_batch_indices,
                        cache_seq_indices=static_cache_seq_indices,
                        attention_mask=static_attention_mask,
                        past_key_values=self._past_key_values,
                    )

                stream.synchronize()

            torch.cuda.current_stream(device=self._device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()

            with torch.cuda.graph(graph, stream=stream, pool=self._mempool):
                static_logits, _ = self._model.forward(
                    input_ids=static_input_ids,
                    position_ids=static_position_ids,
                    cache_batch_indices=static_cache_batch_indices,
                    cache_seq_indices=static_cache_seq_indices,
                    attention_mask=static_attention_mask,
                    past_key_values=self._past_key_values,
                )

            def replay(
                input_ids: torch.Tensor,
                position_ids: torch.Tensor,
                cache_batch_indices: torch.Tensor,
                cache_seq_indices: torch.Tensor,
                attention_mask: torch.Tensor,
            ):
                """
                Copy inputs into the slice of static tensors
                matching the current batch size
                """
                static_input_ids.copy_(input_ids)
                static_position_ids.copy_(position_ids)
                static_cache_batch_indices.copy_(cache_batch_indices)
                static_cache_seq_indices.copy_(cache_seq_indices)
                static_attention_mask.copy_(attention_mask)

                graph.replay()

                # Return the slice of logits corresponding to the actual batch size
                return static_logits.clone()

            return replay

    def gather(
        self, batch_idx: int, src_indices: torch.Tensor, dest_indices: torch.Tensor
    ):
        self._past_key_values.gather(batch_idx, src_indices, dest_indices)

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        batch_idx: int,
        cache_seq_indices: torch.Tensor,
        attention_mask: torch.Tensor,
    ):
        attention_mask = util.invert_mask(attention_mask)

        cache_batch_indices = torch.zeros(
            (input_ids.size(-1),), dtype=torch.long, device=self._device
        )

        with self._past_key_values.prefill_context(input_ids.size(-1), batch_idx):
            self._model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
                past_key_values=self._past_key_values,
            )

    def reset(self):
        self._past_key_values.clear()

    def remove_requests(self, batch_indices: torch.Tensor):
        self._past_key_values.clear(batch_indices)
