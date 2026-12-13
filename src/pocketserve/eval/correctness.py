"""Build the Hugging Face oracle and compare lossless decoding against it."""

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from pocketserve.hub import load_tokenizer, resolve_model_dir
from pocketserve.runtime import gpu_lock


@dataclass(frozen=True)
class Oracle:
    """Reference token IDs, prefill logits, and WikiText-2 perplexity."""

    prompts: list[list[int]]
    prefill_logits: Tensor
    greedy_tokens: Tensor
    step_top_ids: Tensor
    step_top_logits: Tensor
    wikitext_ppl: float
    wikitext_tokens: Tensor


@dataclass(frozen=True)
class GateReport:
    """Result of a correctness or quality gate."""

    passed: bool
    exact_match_pct: float
    max_logit_diff: float
    near_ties: int
    detail: str


def oracle_path(results_dir: Path) -> Path:
    """Return the location of the saved oracle under a results directory."""
    return results_dir / "oracle" / "oracle.pt"


def build_oracle(model_id: str, results_dir: Path) -> Oracle:
    """Generate and atomically save a BF16 GPU oracle for the named model."""
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM

    from pocketserve.eval.quality import perplexity

    model_dir = resolve_model_dir(model_id)
    tokenizer = load_tokenizer(model_dir)
    prompt_file = Path(__file__).resolve().parents[3] / "benchmarks/prompts/oracle_prompts.jsonl"
    prompts = [
        tokenizer.encode(json.loads(line)["text"]).ids
        for line in prompt_file.read_text().splitlines()
        if line.strip()
    ]
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(dataset["text"])
    wikitext_tokens = torch.tensor(tokenizer.encode(text).ids, dtype=torch.int64)

    with gpu_lock(), torch.inference_mode():
        model: Any = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        model = model.to("cuda").eval()
        all_logits = []
        all_tokens = []
        all_top_ids = []
        all_top_logits = []
        for prompt in prompts:
            ids = torch.tensor([prompt], dtype=torch.int64, device="cuda")
            output = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            logits = output.logits[0, -1].float()
            all_logits.append(logits.cpu())
            token = logits.argmax().reshape(1, 1)
            generated = [token.item()]
            top = logits.topk(16)
            top_ids = [top.indices.cpu()]
            top_logits = [top.values.cpu()]
            cache = output.past_key_values
            for _ in range(63):
                output = model(
                    input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1
                )
                cache = output.past_key_values
                logits = output.logits[0, -1].float()
                top = logits.topk(16)
                top_ids.append(top.indices.cpu())
                top_logits.append(top.values.cpu())
                token = logits.argmax().reshape(1, 1)
                generated.append(token.item())
            all_tokens.append(generated)
            all_top_ids.append(torch.stack(top_ids))
            all_top_logits.append(torch.stack(top_logits))
            del output, cache, logits

        def model_fn(ids: Tensor) -> Tensor:
            return model(input_ids=ids.to("cuda"), use_cache=False).logits[0].float()

        ppl = perplexity(model_fn, wikitext_tokens)
        oracle = Oracle(
            prompts=prompts,
            prefill_logits=torch.stack(all_logits),
            greedy_tokens=torch.tensor(all_tokens, dtype=torch.int64),
            step_top_ids=torch.stack(all_top_ids),
            step_top_logits=torch.stack(all_top_logits),
            wikitext_ppl=ppl,
            wikitext_tokens=wikitext_tokens,
        )

    path = oracle_path(results_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".oracle-", suffix=".pt", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
    try:
        torch.save(
            {
                "prompts": oracle.prompts,
                "prefill_logits": oracle.prefill_logits,
                "greedy_tokens": oracle.greedy_tokens,
                "step_top_ids": oracle.step_top_ids,
                "step_top_logits": oracle.step_top_logits,
                "wikitext_ppl": oracle.wikitext_ppl,
                "wikitext_tokens": oracle.wikitext_tokens,
            },
            temporary_path,
        )
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return oracle


def load_oracle(results_dir: Path) -> Oracle:
    """Load the oracle saved in a results directory onto the CPU."""
    data = torch.load(oracle_path(results_dir), map_location="cpu", weights_only=True)
    return Oracle(**data)


def check_lossless(tokens: Tensor, step_logits: Tensor, oracle: Oracle) -> GateReport:
    """Compare greedy IDs and report max logit difference across prefill and stored top IDs.

    Near-tie noise uses only the stored top IDs on the matching prefix.
    """
    if (
        tokens.ndim != 2
        or tokens.shape[0] != oracle.greedy_tokens.shape[0]
        or not 0 < tokens.shape[1] <= oracle.greedy_tokens.shape[1]
    ):
        raise ValueError(
            "tokens must have one nonempty row per oracle prompt, no longer than the oracle"
        )
    if step_logits.ndim != 3 or step_logits.shape[:2] != tokens.shape:
        raise ValueError("step logits must have one vocabulary row for each token")
    expected = oracle.greedy_tokens[:, : tokens.shape[1]].to(tokens.device)
    mismatches = tokens != expected
    exact_match_pct = 100.0 * (tokens.numel() - mismatches.sum().item()) / tokens.numel()
    top_ids = oracle.step_top_ids[:, : tokens.shape[1]].to(step_logits.device)
    top_logits = oracle.step_top_logits[:, : tokens.shape[1]].to(step_logits.device)
    compared_logits = step_logits.gather(-1, top_ids).float()
    differences = (compared_logits - top_logits.float()).abs()
    prefill_logits = oracle.prefill_logits.to(step_logits.device).float()
    prefill = step_logits[:, 0].float()
    prefill_differences = (prefill - prefill_logits).abs()
    finite = bool(
        torch.isfinite(compared_logits).all()
        and torch.isfinite(top_logits).all()
        and torch.isfinite(differences).all()
        and torch.isfinite(prefill).all()
        and torch.isfinite(prefill_logits).all()
        and torch.isfinite(prefill_differences).all()
    )
    max_diff = (
        max(differences.max().item(), prefill_differences.max().item()) if finite else float("inf")
    )
    near_ties = 0
    failures = 0
    details = []
    for row in range(tokens.shape[0]):
        positions = mismatches[row].nonzero().flatten()
        if positions.numel() == 0:
            continue
        first = int(positions[0].item())
        top_two = oracle.step_top_logits[row, first, :2]
        margin = (top_two[0] - top_two[1]).item()
        row_diff = differences[row, : first + 1].max().item()
        details.append(
            f"prompt {row} token {first}: margin {margin:.4g}, logit difference {row_diff:.4g}"
        )
        if finite and row_diff > margin:
            near_ties += 1
        else:
            failures += 1
    detail = (
        f"{exact_match_pct:.4g}% of compared tokens matched; {near_ties} near ties "
        f"and {failures} large-margin divergences."
        + (" " + "; ".join(details) + "." if details else "")
    )
    if not finite:
        detail += " Non-finite compared logit or difference."
    return GateReport(finite and failures == 0, exact_match_pct, max_diff, near_ties, detail)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build the Hugging Face correctness oracle")
    parser.add_argument("--build-oracle", action="store_true", required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    oracle = build_oracle(args.model_id, args.results_dir)
    print(f"WikiText-2 perplexity: {oracle.wikitext_ppl:.6f}")


if __name__ == "__main__":
    _main()
