"""Reproducible request mixes drawn from tokenized ShareGPT conversations."""

import json
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

REPO_ID = "anon8231489123/ShareGPT_Vicuna_unfiltered"
SHAREGPT_REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
FILENAME = "ShareGPT_V3_unfiltered_cleaned_split.json"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class WorkloadRequest:
    """A prompt, its requested generation length, and its arrival in decode steps."""

    prompt_token_ids: list[int]
    max_new_tokens: int
    arrival_step: int = 0
    arrival_time_s: float = 0.0


def download_sharegpt(data_dir: Path = DATA_DIR) -> Path:
    """Download the pinned ShareGPT file once and record its exact Hub revision."""
    path = data_dir / FILENAME
    manifest_path = data_dir / "manifest.json"
    if path.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("revision") == SHAREGPT_REVISION:
            return path
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            REPO_ID, FILENAME, repo_type="dataset", revision=SHAREGPT_REVISION, local_dir=data_dir
        )
        manifest_path.write_text(
            json.dumps(
                {"repo_id": REPO_ID, "revision": SHAREGPT_REVISION, "filename": FILENAME}, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
    except Exception as exc:
        raise RuntimeError(f"Cannot download ShareGPT dataset {REPO_ID}/{FILENAME}: {exc}") from exc
    return path


class _Conversation(TypedDict):
    conversations: list[dict[str, str]]


@lru_cache(maxsize=1)
def _conversations(path: Path) -> list[_Conversation]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _token_pool(tokenizer: Tokenizer, rng: random.Random, path: Path, min_tokens: int) -> list[int]:
    conversations = _conversations(path)
    if not conversations:
        raise ValueError(f"ShareGPT corpus is empty: {path}")
    indices = list(range(len(conversations)))
    rng.shuffle(indices)
    for index in indices:
        messages = conversations[index]["conversations"]
        text = "\n".join(
            message["value"] for message in messages if isinstance(message.get("value"), str)
        )
        if text:
            tokens = tokenizer.encode(text, add_special_tokens=False).ids
            if len(tokens) >= min_tokens:
                return tokens
    raise ValueError(f"No ShareGPT conversation contains {min_tokens} tokens: {path}")


def _pool(
    tokenizer: Tokenizer, rng: random.Random, data_path: Path | None, length: int
) -> list[int]:
    path = data_path if data_path is not None else download_sharegpt()
    return _token_pool(tokenizer, rng, path, length)


def _span(tokens: list[int], length: int, rng: random.Random) -> list[int]:
    start = rng.randrange(len(tokens) - length + 1)
    return tokens[start : start + length]


def track_a_prompt(length: int) -> list[int]:
    """Return a fixed, versioned ShareGPT token sequence for a supported length."""
    if length not in (128, 1024, 4096, 8192):
        raise ValueError(f"Unsupported Track A prompt length: {length}")
    path = Path(__file__).parent / "prompts" / "track_a_prompts.json"
    with path.open(encoding="utf-8") as handle:
        prompts: dict[str, list[int]] = json.load(handle)
    return prompts[str(length)][:length]


def variable_mix(
    tokenizer: Tokenizer,
    seed: int = 0,
    num_requests: int = 32,
    data_path: Path | None = None,
    request_rate: float | None = None,
) -> list[WorkloadRequest]:
    """Create a seeded log-normal prompt and generation length workload."""
    if not 32 <= num_requests <= 64:
        raise ValueError("variable mix requires between 32 and 64 requests")
    if request_rate is not None and request_rate <= 0:
        raise ValueError("request_rate must be positive")
    rng = random.Random(seed)
    tokens = _pool(tokenizer, rng, data_path, 1024)
    requests = []
    for index in range(num_requests):
        prompt_len = max(64, min(1024, round(rng.lognormvariate(5.5, 0.8))))
        output_len = max(32, min(512, round(rng.lognormvariate(4.8, 0.7))))
        requests.append(
            WorkloadRequest(
                _span(tokens, prompt_len, rng),
                output_len,
                arrival_time_s=index / request_rate if request_rate else 0.0,
            )
        )
    return requests


def shared_prefix_mix(
    tokenizer: Tokenizer,
    seed: int = 0,
    num_requests: int = 32,
    data_path: Path | None = None,
    request_rate: float | None = None,
) -> list[WorkloadRequest]:
    """Create requests with one shared system prompt and distinct query spans."""
    if num_requests < 1:
        raise ValueError("num_requests must be positive")
    if request_rate is not None and request_rate <= 0:
        raise ValueError("request_rate must be positive")
    rng = random.Random(seed)
    tokens = _pool(tokenizer, rng, data_path, 1500)
    prefix = _span(tokens, 1500, rng)
    # A distinct first token guarantees that every query differs immediately.
    starts: dict[int, list[int]] = {}
    for index, token in enumerate(tokens[: len(tokens) - 127]):
        starts.setdefault(token, []).append(index)
    if len(starts) < num_requests:
        raise ValueError("ShareGPT token pool has too few distinct query starts")
    first_tokens = rng.sample(list(starts), num_requests)
    requests = []
    for index, token in enumerate(first_tokens):
        start = rng.choice(starts[token])
        query = tokens[start : start + 128]
        requests.append(
            WorkloadRequest(
                prefix + query, 256, arrival_time_s=index / request_rate if request_rate else 0.0
            )
        )
    return requests


def speculative_domain(tokenizer: Tokenizer, domain: str) -> list[WorkloadRequest]:
    """Tokenize the fixed code, technical QA, or creative-writing prompt set."""
    if domain not in {"code", "qa", "creative"}:
        raise ValueError(f"Unknown speculative decoding domain: {domain}")
    path = Path(__file__).resolve().parent / "prompts" / f"spec_{domain}.jsonl"
    with path.open(encoding="utf-8") as handle:
        return [
            WorkloadRequest(
                tokenizer.encode(json.loads(line)["text"], add_special_tokens=False).ids, 512
            )
            for line in handle
            if line.strip()
        ]


def interruption(
    tokenizer: Tokenizer, seed: int = 0, data_path: Path | None = None
) -> list[WorkloadRequest]:
    """Generate eight active requests and a long prefill arriving at decode step 80."""
    rng = random.Random(seed)
    tokens = _pool(tokenizer, rng, data_path, 4096)
    requests = [WorkloadRequest(_span(tokens, 128, rng), 256) for _ in range(8)]
    requests.append(WorkloadRequest(_span(tokens, 4096, rng), 256, arrival_step=80))
    return requests
