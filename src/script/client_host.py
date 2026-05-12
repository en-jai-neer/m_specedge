import argparse
import os
import subprocess
import sys
from pathlib import Path
import socket

import yaml

import log

SPECEDGE_ROOT = Path(__file__).absolute().parents[2]


def main(config_file: str):
    with open(config_file, "r") as file:
        config = yaml.safe_load(file)

    # base configuration
    result_path = config["base"]["result_path"]
    exp_name = config["base"]["exp_name"]
    if config["base"].get("dtype"):
        dtype = config["base"]["dtype"]
    else:
        dtype = config["client"]["dtype"]
    seed = config["base"]["seed"]
    ssh_key = config["base"]["ssh_key"]
    optimization = config["opt"]
    max_len = config["base"]["max_len"]

    log_config = log.get_default_log_config(Path(result_path) / exp_name, "client_host")
    log.configure_logging(log_config)
    log.log_unexpected_exception()

    logger = log.get_logger()

    logger.info("Starting client host")

    logger.debug("result_path: %s", result_path)
    logger.debug("exp_name: %s", exp_name)

    # client configuration
    host = config["client"]["host"]
    base_process_name = config["client"]["process_name"]
    draft_model = config["client"]["draft_model"]
    dataset = config["client"]["dataset"]
    max_n_beams = config["client"]["max_n_beams"]
    max_beam_len = config["client"]["max_beam_len"]
    max_branch_width = config["client"]["max_branch_width"]
    max_budget = config["client"]["max_budget"]
    req_offset = config["client"]["req_offset"]
    sample_req_cnt = config["client"]["sample_req_cnt"]
    reasoning = config["client"]["reasoning"]
    quantize = config["client"].get("quantize", "none") or "none"

    logger.debug("draft_model: %s", draft_model)
    logger.debug("dataset: %s", dataset)
    logger.debug("max_n_beams: %s", max_n_beams)
    logger.debug("max_beam_len: %s", max_beam_len)
    logger.debug("max_branch_width: %s", max_branch_width)
    logger.debug("max_budget: %s", max_budget)
    logger.debug("reasoning: %s", reasoning)

    # client praoctive draft configuration
    proactive_type = config["client"]["proactive"]["type"]
    proactive_max_n_beams = config["client"]["proactive"]["max_n_beams"]
    proactive_max_beam_len = config["client"]["proactive"]["max_beam_len"]
    proactive_max_branch_width = config["client"]["proactive"]["max_branch_width"]
    proactive_max_budget = config["client"]["proactive"]["max_budget"]
    phase_switching = config["client"].get("phase_switching", False)
    phase_confidence_threshold = config["client"].get("phase_confidence_threshold", 0.8)
    phase_min_tokens = config["client"].get("phase_min_tokens", 4)
    phase_softmax_threshold = config["client"].get("phase_softmax_threshold", "null")
    softmax_cumulative = config["client"].get("softmax_cumulative", False)

    proactive_confidence_threshold = config["client"]["proactive"].get("confidence_threshold", "null")
    proactive_max_depth_reduction = config["client"]["proactive"].get("max_depth_reduction", "null")
    proactive_depth_reduction_mode = config["client"]["proactive"].get("depth_reduction_mode", "single")
    proactive_multi_child_limit = config["client"]["proactive"].get("multi_child_limit", "null")
    adaptive_proactive = config["client"]["proactive"].get("adaptive", False)
    dynamic_offload = config["client"].get("dynamic_offload", False)
    offload_threshold = config["client"].get("offload_threshold", 1.5)
    phase_allow_return = config["client"].get("phase_allow_return", False)
    phase_max_edge_tokens = config["client"].get("phase_max_edge_tokens", 0)
    break_beam_len = config["client"].get("break_beam_len", 0)
    chain_max_beam_len = config["client"].get("chain_max_beam_len", 0)
    chain_grow_threshold = config["client"].get("chain_grow_threshold", 0)

    logger.debug("proactive_type: %s", proactive_type)
    logger.debug("proactive_max_n_beams: %s", proactive_max_n_beams)
    logger.debug("proactive_max_beam_len: %s", proactive_max_beam_len)
    logger.debug("proactive_max_branch_width: %s", proactive_max_branch_width)
    logger.debug("proactive_max_budget: %s", proactive_max_budget)
    logger.debug("proactive_confidence_threshold: %s", proactive_confidence_threshold)

    # experiment configuration
    max_new_tokens = config["client"]["max_new_tokens"]
    max_request_num = config["client"]["max_request_num"]

    additional_latency = config["client"].get("additional_latency_ms", 0)

    # CARROT router (additive — disabled by default)
    router_cfg = config["client"].get("router", {}) or {}
    router_enabled = bool(router_cfg.get("enabled", False))
    router_meta = router_cfg.get("meta", "") or ""
    router_lambda = router_cfg.get("lambda", None)
    router_device = router_cfg.get("device", "") or ""
    router_force_decision = router_cfg.get("force_decision", "") or ""

    # node configuration
    nodes = config["node"]
    logger.debug("nodes: %s", nodes)

    ssh_processes = {}
    client_idx = 0
    for node_name, node_info in nodes.items():
        for client_info in node_info:
            device = client_info["device"]

            logger.info("Starting a client_%s on %s, %s", client_idx, node_name, device)

            env_vars = {
                "SPECEDGE_OPTIMIZATION": optimization,
                "SPECEDGE_RESULT_PATH": result_path,
                "SPECEDGE_EXP_NAME": exp_name,
                "SPECEDGE_PROCESS_NAME": f"{base_process_name}_{client_idx}",
                "SPECEDGE_SEED": seed,
                "SPECEDGE_MAX_LEN": max_len,
                "SPECEDGE_DRAFT_MODEL": draft_model,
                "SPECEDGE_DEVICE": device,
                "SPECEDGE_DTYPE": dtype,
                "SPECEDGE_DATASET": dataset,
                "SPECEDGE_MAX_N_BEAMS": max_n_beams,
                "SPECEDGE_MAX_BEAM_LEN": max_beam_len,
                "SPECEDGE_MAX_BRANCH_WIDTH": max_branch_width,
                "SPECEDGE_MAX_BUDGET": max_budget,
                "SPECEDGE_PROACTIVE_TYPE": proactive_type,
                "SPECEDGE_PROACTIVE_MAX_N_BEAMS": proactive_max_n_beams,
                "SPECEDGE_PROACTIVE_MAX_BEAM_LEN": proactive_max_beam_len,
                "SPECEDGE_PROACTIVE_MAX_BRANCH_WIDTH": proactive_max_branch_width,
                "SPECEDGE_PROACTIVE_MAX_BUDGET": proactive_max_budget,
                "SPECEDGE_PHASE_SWITCHING": str(phase_switching),
                "SPECEDGE_PHASE_CONFIDENCE_THRESHOLD": str(phase_confidence_threshold),
                "SPECEDGE_PHASE_MIN_TOKENS": str(phase_min_tokens),
                "SPECEDGE_PHASE_SOFTMAX_THRESHOLD": str(phase_softmax_threshold),
                "SPECEDGE_SOFTMAX_CUMULATIVE": str(softmax_cumulative),
                "SPECEDGE_PROACTIVE_CONFIDENCE_THRESHOLD": proactive_confidence_threshold,
                "SPECEDGE_PROACTIVE_MAX_DEPTH_REDUCTION": proactive_max_depth_reduction,
                "SPECEDGE_PROACTIVE_DEPTH_REDUCTION_MODE": proactive_depth_reduction_mode,
                "SPECEDGE_PROACTIVE_MULTI_CHILD_LIMIT": proactive_multi_child_limit,
                "SPECEDGE_ADAPTIVE_PROACTIVE": str(adaptive_proactive),
                "SPECEDGE_DYNAMIC_OFFLOAD": str(dynamic_offload),
                "SPECEDGE_OFFLOAD_THRESHOLD": str(offload_threshold),
                "SPECEDGE_PHASE_ALLOW_RETURN": str(phase_allow_return),
                "SPECEDGE_PHASE_MAX_EDGE_TOKENS": str(phase_max_edge_tokens),
                "SPECEDGE_MAX_NEW_TOKENS": max_new_tokens,
                "SPECEDGE_MAX_REQUEST_NUM": max_request_num,
                "SPECEDGE_REQ_OFFSET": req_offset,
                "SPECEDGE_SAMPLE_REQ_CNT": sample_req_cnt,
                "SPECEDGE_HOST": host,
                "SPECEDGE_ADDITIONAL_LATENCY_MS": additional_latency,
                "SPECEDGE_CLIENT_IDX": client_idx,
                "SPECEDGE_REASONING": reasoning,
                "SPECEDGE_QUANTIZE": quantize,
                "SPECEDGE_BREAK_BEAM": str(break_beam_len),
                "SPECEDGE_CHAIN_MAX_BEAM": str(chain_max_beam_len),
                "SPECEDGE_CHAIN_GROW_THRESHOLD": str(chain_grow_threshold),
                "SPECEDGE_ROUTER_ENABLED": str(router_enabled),
                "SPECEDGE_ROUTER_META": router_meta,
                "SPECEDGE_ROUTER_LAMBDA": "" if router_lambda is None else str(router_lambda),
                "SPECEDGE_ROUTER_DEVICE": router_device,
                "SPECEDGE_FORCE_DECISION": router_force_decision,
            }

            # Forward optional env vars if set in parent process
            for passthrough in [
                "SPECEDGE_PROFILE", "SPECEDGE_USE_TCP", "SPECEDGE_SKIP_MASK",
                "SPECEDGE_BITMASK", "SPECEDGE_PIPELINED", "SPECEDGE_PIPELINE_DEPTH",
                "SPECEDGE_NO_SPEC", "SPECEDGE_MAX_ADAPTIVE_BEAM",
                "SPECEDGE_USE_BREAK_DEPTH", "SPECEDGE_USE_JITTER_CAP",
                "SPECEDGE_BOOT_DEPTH", "SPECEDGE_FORCE_DECISION",
            ]:
                val = os.environ.get(passthrough)
                if val:
                    env_vars[passthrough] = val

            cmd = f"cd {SPECEDGE_ROOT} && "

            for key, value in env_vars.items():
                cmd += f'export {key}="{value}" && '

            hostname = socket.gethostname()
            if "rudi" in hostname:
                cmd += "bash ./script_jetson/client.sh"
            elif "kingpin" in hostname:
                cmd += "bash ./script_kingpin/client.sh"
            else:
                cmd += "bash ./script/client.sh"

            logger.debug("cmd: %s", cmd)
            print("here!", ssh_key, node_name, cmd)
            if node_name == "localhost":
                process = subprocess.Popen(  # noqa: S603
                    ["bash", "-c", cmd],  # noqa: S607
                    stdout=subprocess.PIPE,
                    stderr=sys.stderr.buffer,
                    text=True,
                )
            else:
                process = subprocess.Popen(  # noqa: S603
                    ["ssh", "-i", ssh_key, node_name, cmd],  # noqa: S607
                    stdout=subprocess.PIPE,
                    stderr=sys.stderr.buffer,
                    text=True,
                )

            ssh_processes[client_idx] = process
            client_idx += 1

    for client_idx, process in ssh_processes.items():
        process.wait()
        logger.info("client_%d finished", client_idx)

    logger.info("All clients finished")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str)
    args = parser.parse_args()

    main(args.config)
