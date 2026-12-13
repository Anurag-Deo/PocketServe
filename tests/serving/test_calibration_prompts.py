"""Calibration examples are independent of the quality-gate prompts."""

import json
from pathlib import Path

from pocketserve.hub import load_tokenizer, resolve_model_dir
from pocketserve.serving.engine import default_calibration_prompts


def test_calibration_prompts_are_valid_and_disjoint_from_gate() -> None:
    prompts = default_calibration_prompts()
    assert len(prompts) == 3
    assert all(prompt and all(0 <= token < 151936 for token in prompt) for prompt in prompts)
    tokenizer = load_tokenizer(resolve_model_dir("Qwen/Qwen3-1.7B"))
    gate_file = Path(__file__).resolve().parents[2] / "benchmarks/prompts/oracle_prompts.jsonl"
    gate = [
        tokenizer.encode(json.loads(line)["text"]).ids
        for line in gate_file.read_text().splitlines()
    ]
    assert len(gate) == 8
    assert all(list(prompt) not in gate for prompt in prompts)
