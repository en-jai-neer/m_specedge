import asyncio
import random
import time
from pathlib import Path

import grpc
import torch

import log
import util
from config import SpecEdgeClientConfig as config
from specedge.client.specexec import SpecExecClient
from specedge.engine.graph import GraphEngine
from specedge_grpc import specedge_pb2, specedge_pb2_grpc


async def main():
    logger = log.get_logger()
    logger.info("Starting SpecEdge Client")

    logger.info(
        "Initializing model %s, %s on %s",
        config.draft_model,
        config.dtype,
        config.device,
    )
    draft_model = util.load_graph_model(
        name=config.draft_model,
        device=config.device,
        dtype=config.dtype,
        quantize=config.quantize,
        max_n_beams=config.max_n_beams,
    )

    use_cuda_graph = config.dtype != torch.int8 and config.quantize in ("none", "gptq", "bnb4")
    logger.info("Initializing engine (CUDA graph: %s)", use_cuda_graph)
    engine = GraphEngine(
        model=draft_model,
        max_len=config.max_len,
        max_n_beams=config.max_n_beams,
        use_cuda_graph=use_cuda_graph,
    )

    logger.info("Initializing tokenizer %s", config.draft_model)
    tokenizer = util.load_tokenizer(config.draft_model)

    # Router-enabled path forces the thinking-ready chat template so the draft
    # prefill (run concurrently with the router) can be reused for any
    # decision via an incremental <think>...</think> suffix.
    dataset_reasoning = True if config.router_enabled else config.reasoning
    logger.info("Initializing dataset %s (router=%s)", config.dataset, config.router_enabled)
    dataset = util.load_dataset(
        config.dataset, model_name=config.draft_model, reasoning=dataset_reasoning
    )

    router = None
    if config.router_enabled:
        if config.force_decision:
            logger.info(
                "SPECEDGE_FORCE_DECISION=%s set; skipping router load",
                config.force_decision,
            )
        else:
            from specedge.router import CarrotQwenRouter

            if not config.router_meta:
                raise ValueError("SPECEDGE_ROUTER_ENABLED=True but SPECEDGE_ROUTER_META is empty")
            meta_path = Path(config.router_meta)
            ckpt_dir = meta_path.parent if meta_path.is_file() else meta_path
            logger.info("Loading CARROT router from %s on %s", ckpt_dir, config.router_device)
            router = CarrotQwenRouter(
                checkpoint_dir=str(ckpt_dir),
                lambda_override=config.router_lambda,
                device=config.router_device,
            )

    max_req_num = (
        len(dataset) if config.max_request_num == -1 else config.max_request_num
    )

    req_indices = list(range(len(dataset)))
    if config.dataset.lower() in ("mmlu_pro", "math500", "gsm8k", "gsm8k_fewshot", "humaneval", "ifeval"):
        req_indices = req_indices[config.req_offset : config.req_offset + config.sample_req_cnt]
    else:
        req_indices = req_indices[config.req_offset : max_req_num][:: config.sample_req_cnt]
        random.seed(config.client_idx)
        random.shuffle(req_indices)

    with grpc.insecure_channel(config.host) as channel:
        stub = specedge_pb2_grpc.SpecEdgeServiceStub(channel)
        _ = stub.Sync(specedge_pb2.SyncRequest())

    logger.info("Starting %s requests", config.max_request_num)
    for i, req_idx in enumerate(req_indices):
        logger.info("Request %s/%s, req_idx: %s", i + 1, len(req_indices), req_idx)
        if config.router_enabled:
            await generate_routed(
                req_idx=req_idx,
                prompt=dataset[req_idx],
                engine=engine,
                tokenizer=tokenizer,
                router=router,
            )
        else:
            await generate(
                req_idx=req_idx,
                prompt=dataset[req_idx],
                engine=engine,
                tokenizer=tokenizer,
            )


async def generate(engine, tokenizer, req_idx: int, prompt: str):
    client = SpecExecClient(
        engine=engine,
        tokenizer=tokenizer,
        prompt=prompt,
        max_len=config.max_len,
    )

    await client.generate(req_idx)


async def generate_routed(engine, tokenizer, router, req_idx: int, prompt: str):
    """Router-enabled generate.

    Runs the CARROT router concurrently with the draft prefill (which is
    on the thinking-ready chat template). Once the decision arrives:

      * ``edge_thinking`` -> autoregressive on draft, no template change
      * ``edge``          -> append ``<think>...</think>`` and AR on draft
      * ``specedge``      -> append ``<think>...</think>`` and run the
                             existing SpecEdge speculative pipeline
    """
    client = SpecExecClient(
        engine=engine,
        tokenizer=tokenizer,
        prompt=prompt,
        max_len=config.max_len,
    )

    t0 = time.perf_counter()
    pure_router_ms = 0.0
    if config.force_decision:
        await asyncio.to_thread(client.do_prefill)
        decision = config.force_decision
    else:
        async def _timed_route():
            nonlocal pure_router_ms
            r_t0 = time.perf_counter()
            res = await asyncio.to_thread(router.route, prompt)
            pure_router_ms = (time.perf_counter() - r_t0) * 1000.0
            return res

        router_task = asyncio.ensure_future(_timed_route())
        await asyncio.to_thread(client.do_prefill)
        decision = await router_task
    router_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    client.set_router_result(router_elapsed_ms, score=None, pure_router_ms=pure_router_ms)
    log.get_logger().info(
        "Router decision req_idx=%d: %s (%.1f ms)",
        req_idx, decision, router_elapsed_ms,
    )

    if decision != "edge_thinking":
        suffix_text = "<think>\n\n</think>\n\n"
        suffix_ids = tokenizer.encode(
            suffix_text, add_special_tokens=False, return_tensors="pt"
        ).to(config.device)
        client.extend_prefix(suffix_ids, suffix_text)

    if decision == "specedge":
        await client.generate_with_router(req_idx)
    else:
        await client.generate_edge_only(req_idx)


if __name__ == "__main__":
    log_dir = Path(config.result_path) / config.exp_name
    log_config = log.get_default_log_config(log_dir, config.process_name)
    log.configure_logging(log_config)
    log.log_unexpected_exception()

    asyncio.run(main())
