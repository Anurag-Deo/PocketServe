"""Access to model files: where a model is stored, how it is tokenised, where generation ends."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download
from tokenizers import Tokenizer


def resolve_model_dir(model_id: str) -> Path:
    """Return the local directory of a model, downloading it from the Hub on first use."""
    return Path(snapshot_download(model_id))


def load_eos_ids(model_dir: Path) -> frozenset[int]:
    """Return the token IDs that end a generation, as listed in the model's generation config."""
    config = json.loads((model_dir / "generation_config.json").read_text())
    eos = config["eos_token_id"]
    return frozenset(eos if isinstance(eos, list) else [eos])


def load_tokenizer(model_dir: Path) -> Tokenizer:
    """Return the model's fast tokenizer."""
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))
