"""Compare greedy decoding alone and in an eight-request B10 batch."""

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from pocketserve.config import EngineConfig
from pocketserve.hub import resolve_model_dir
from pocketserve.runtime import gpu_lock
from pocketserve.serving.engine import LLMEngine, RunResult
from pocketserve.serving.sampling import SamplingParams

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.workloads import track_a_prompt

BATCH_SIZE = 8
PROMPT_LENGTH = 128
MAX_NEW_TOKENS = 64
TARGET_ID = 7


def validate_finite_logits(logits: dict[int, Tensor]) -> None:
    """Reject nonfinite values in any recorded request, not just the target."""
    for request_id, rows in logits.items():
        if not torch.isfinite(rows).all():
            raise ValueError(f"logits for request {request_id} must be finite")


def compare_outputs(
    alone_tokens: list[int],
    alone_logits: Tensor,
    batch_tokens: list[int],
    batch_logits: Tensor,
) -> dict[str, Any]:
    """Compare logits through the first token mismatch, while histories still match."""
    if (
        not alone_tokens
        or len(alone_tokens) != len(batch_tokens)
        or alone_logits.ndim != 2
        or batch_logits.shape != alone_logits.shape
        or alone_logits.shape[0] != len(alone_tokens)
        or alone_logits.shape[1] < 2
    ):
        raise ValueError("generation lengths and logit shapes must match and be nonempty")
    alone = alone_logits.float()
    batch = batch_logits.float()
    if not torch.isfinite(alone).all() or not torch.isfinite(batch).all():
        raise ValueError("logits must be finite")

    first_divergence = None
    positions = len(alone_tokens)
    for step, (alone_id, batch_id) in enumerate(zip(alone_tokens, batch_tokens, strict=True)):
        if alone_id != batch_id:
            positions = step + 1
            alone_top = alone[step].topk(2).values
            batch_top = batch[step].topk(2).values
            first_divergence = {
                "step": step,
                "alone_token_id": alone_id,
                "batch_token_id": batch_id,
                "alone_margin": (alone_top[0] - alone_top[1]).item(),
                "batch_margin": (batch_top[0] - batch_top[1]).item(),
            }
            break
    max_diff = (alone[:positions] - batch[:positions]).abs().max().item()
    if not math.isfinite(max_diff) or (
        first_divergence is not None
        and not all(
            math.isfinite(first_divergence[key]) for key in ("alone_margin", "batch_margin")
        )
    ):
        raise ValueError("logit differences and margins must be finite")
    return {
        "max_logit_diff": max_diff,
        "compared_positions": positions,
        "first_divergence": first_divergence,
    }


def _selected(result: RunResult, request_id: int) -> tuple[list[int], Tensor]:
    generation = next(g for g in result.generations if g.request_id == request_id)
    return generation.token_ids, result.step_logits[request_id]


def main(argv: list[str] | None = None) -> None:
    """Run the experiment under the GPU lock and write its reproducibility metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/batch_invariance.json"))
    args = parser.parse_args(argv)
    config = replace(
        EngineConfig.for_stage("B10"),
        quant="bf16",
        kv_dtype="bf16",
        max_batch_size=BATCH_SIZE,
        max_seq_len=PROMPT_LENGTH + MAX_NEW_TOKENS,
    )
    corpus = track_a_prompt(1024)
    prompts = [corpus[i * PROMPT_LENGTH : (i + 1) * PROMPT_LENGTH] for i in range(7)]
    prompts.append(track_a_prompt(PROMPT_LENGTH))
    if (
        any(len(prompt) != PROMPT_LENGTH for prompt in prompts)
        or len({tuple(prompt) for prompt in prompts}) != BATCH_SIZE
    ):
        raise ValueError("batch prompts must be distinct and exactly 128 tokens")

    with gpu_lock():
        model_dir = resolve_model_dir(config.model_id)
        engine = LLMEngine(config, frozenset(), model_dir=model_dir)
        params = SamplingParams(max_new_tokens=MAX_NEW_TOKENS, temperature=0.0)
        alone = engine.generate([prompts[TARGET_ID]], params, return_logits=True)
        batched = engine.generate(prompts, params, return_logits=True)
        validate_finite_logits(alone.step_logits)
        validate_finite_logits(batched.step_logits)
        if batched.peak_concurrent_requests != BATCH_SIZE:
            raise RuntimeError(
                f"batch did not reach {BATCH_SIZE} concurrent requests: "
                f"{batched.peak_concurrent_requests} observed"
            )
        alone_tokens, alone_logits = _selected(alone, 0)
        batch_tokens, batch_logits = _selected(batched, TARGET_ID)
        comparison = compare_outputs(alone_tokens, alone_logits, batch_tokens, batch_logits)
        config_data = asdict(config)
        config_data["triton_fusions"] = sorted(config.triton_fusions)
        device = torch.cuda.current_device()
        result = {
            "stage": "B10",
            "gpu": {
                "name": torch.cuda.get_device_name(device),
                "total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
            },
            "model_id": config.model_id,
            "model_snapshot": str(model_dir),
            "config": config_data,
            "workload": {
                "source": "benchmarks/prompts/track_a_prompts.json",
                "prompt_layout": "rows 0-6: 128-token slices of track_a_prompt(1024); "
                "row 7: track_a_prompt(128)",
                "batch_size": BATCH_SIZE,
                "target_request_id": TARGET_ID,
                "prompt_lengths": [len(prompt) for prompt in prompts],
                "max_new_tokens": MAX_NEW_TOKENS,
                "temperature": params.temperature,
                "eos_token_ids": [],
                "prompt_sha256": [
                    hashlib.sha256(json.dumps(prompt).encode("utf-8")).hexdigest()
                    for prompt in prompts
                ],
                "alone_generated_tokens": len(alone_tokens),
                "batch_generated_tokens": len(batch_tokens),
            },
            "peak_concurrent_requests": batched.peak_concurrent_requests,
            **comparison,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
