"""End-to-end model execution option tests."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor

from pocketserve.config import ModelConfig
from pocketserve.eval.correctness import load_oracle
from pocketserve.eval.quality import check_lossy, kl_divergence, perplexity
from pocketserve.hub import resolve_model_dir
from pocketserve.model.attention import AttentionPlan
from pocketserve.model.kv_cache import NoKVCache, StaticKVCache
from pocketserve.model.paged_cache import PagedKVCache
from pocketserve.model.qwen3 import ModelOptions, Qwen3Model
from pocketserve.quant.calibrate import collect_linear_activations
from pocketserve.runtime import gpu_lock
from pocketserve.weights import load_weights

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def checkpoint() -> Iterator[tuple[ModelConfig, dict[str, Tensor], Qwen3Model]]:
    """Load one deterministic real checkpoint, under the GPU lock."""
    with gpu_lock():
        torch.manual_seed(1234)
        directory = resolve_model_dir("Qwen/Qwen3-1.7B")
        config = ModelConfig.from_pretrained(directory)
        weights = load_weights(directory, torch.device("cuda"))
        model = Qwen3Model(config, weights)
    yield config, weights, model
    with gpu_lock():
        # Pytest still holds the yielded tuple until this teardown returns.
        model.to("meta")
        weights.clear()
        del model, weights
        torch.cuda.empty_cache()


def _plan(pasts: list[int], lengths: list[int], *, paged: bool = False) -> AttentionPlan:
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    device = "cuda"
    tables = [[i * 32 + j for j in range(32)] for i in range(len(lengths))]
    slots = [
        tables[i][position // 16] * 16 + position % 16
        for i, (past, length) in enumerate(zip(pasts, lengths, strict=True))
        for position in range(past, past + length)
    ]
    return AttentionPlan(
        torch.tensor(pasts, device=device),
        torch.tensor(lengths, device=device),
        torch.tensor(offsets, device=device),
        torch.tensor([end - 1 for end in offsets[1:]], device=device),
        None if paged else torch.arange(len(lengths), device=device),
        torch.tensor(tables, dtype=torch.int32, device=device) if paged else None,
        torch.tensor(slots, device=device) if paged else None,
        is_decode=all(length == 1 for length in lengths),
    )


def _forward(model: Qwen3Model, prompts: list[list[int]]) -> Tensor:
    lengths = [len(p) for p in prompts]
    plan = _plan([0] * len(prompts), lengths)
    plan = AttentionPlan(
        plan.past_lens,
        plan.tok_lens,
        plan.cu_seqlens,
        torch.arange(sum(lengths), device="cuda"),
        is_decode=False,
    )
    ids = torch.tensor([token for p in prompts for token in p], device="cuda")
    positions = torch.tensor([i for p in prompts for i in range(len(p))], device="cuda")
    return model(ids, positions, plan, NoKVCache())


def _rollout(
    model: Qwen3Model,
    prompts: list[list[int]],
    steps: int,
    *,
    paged: bool = False,
    forced: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    model.options = ModelOptions(
        **{**vars(model.options), "attn_backend": "triton" if paged else "sdpa"}
    )
    logits_by_prompt, tokens_by_prompt = [], []
    for index, prompt in enumerate(prompts):
        cache = (
            PagedKVCache(model.config, torch.device("cuda"), 32)
            if paged
            else StaticKVCache(model.config, torch.device("cuda"), 1, len(prompt) + steps)
        )
        ids = prompt[:]
        logits, tokens = [], []
        for step in range(steps):
            past = 0 if step == 0 else len(ids) - 1
            current = ids[past:]
            result = model(
                torch.tensor(current, device="cuda"),
                torch.arange(past, len(ids), device="cuda"),
                _plan([past], [len(current)], paged=paged),
                cache,
            )[0]
            token = int(result.argmax())
            ids.append(token if forced is None else int(forced[index, step]))
            logits.append(result.cpu())
            tokens.append(token)
        logits_by_prompt.append(torch.stack(logits))
        tokens_by_prompt.append(torch.tensor(tokens))
    return torch.stack(tokens_by_prompt), torch.stack(logits_by_prompt)


def _assert_lossless(expected: Tensor, actual: Tensor) -> None:
    diff = (expected - actual).abs().amax(dim=-1)
    assert diff.max().item() < 1.0
    top = expected.topk(2, dim=-1).values
    margin = top[..., 0] - top[..., 1]
    # The oracle gate checks the first divergence using matching-prefix noise.
    mismatches = expected.argmax(-1) != actual.argmax(-1)
    if diff.ndim > 1:
        noise = diff.cummax(dim=-1).values
        mismatches = mismatches & (mismatches.int().cumsum(dim=-1) == 1)
    else:
        noise = diff
    assert torch.all(~mismatches | (margin < noise))


def test_lossless_helper_rejects_wrong_non_near_tie() -> None:
    """A bounded logit error cannot excuse a large-margin argmax reversal."""
    expected = torch.tensor([[1.0, 0.0]])
    actual = torch.tensor([[0.4, 0.6]])
    with pytest.raises(AssertionError):
        _assert_lossless(expected, actual)


def test_lossless_helper_accepts_matching_prefix_noise() -> None:
    """Noise observed on the matching prefix can explain a later near tie."""
    expected = torch.tensor([[[2.0, 0.0], [1.0, 0.75]]])
    actual = torch.tensor([[[2.4, 0.0], [0.8, 0.85]]])
    _assert_lossless(expected, actual)


@torch.inference_mode()
def test_calibration_caps_input_rows(
    checkpoint: tuple[ModelConfig, dict[str, Tensor], Qwen3Model],
) -> None:
    """Calibration records repeated real inputs with bounded storage."""
    model = checkpoint[2]
    model.options = ModelOptions()
    prompt = (load_oracle(Path("results")).prompts[-1] * 260)[:260]
    activations = collect_linear_activations(model, [prompt, prompt])
    name, _ = model.linears()[0]
    assert set(activations) == {name for name, _ in model.linears()} | {"lm_head.weight"}
    assert activations[name].shape == (512, model.config.hidden_size)
    torch.testing.assert_close(activations[name][:252], activations[name][260:])
    assert activations["lm_head.weight"].shape[0] == 2


@torch.inference_mode()
def test_paged_decode_ignores_padding_slots(
    checkpoint: tuple[ModelConfig, dict[str, Tensor], Qwen3Model],
) -> None:
    """A graph-padding row neither stores KV nor alters a real sequence."""
    model = checkpoint[2]
    model.options = ModelOptions(attn_backend="triton")
    device = torch.device("cuda")
    single = PagedKVCache(model.config, device, 64)
    padded = PagedKVCache(model.config, device, 64)
    expected = model(
        torch.tensor([42], device=device),
        torch.tensor([0], device=device),
        _plan([0], [1], paged=True),
        single,
    )
    plan = AttentionPlan(
        torch.tensor([0, 0], device=device),
        torch.tensor([1, 0], device=device),
        torch.tensor([0, 1, 2], device=device),
        torch.tensor([0], device=device),
        block_tables=torch.tensor(
            [[*range(32)], [*range(32, 64)]], dtype=torch.int32, device=device
        ),
        slot_mapping=torch.tensor([0, -1], device=device),
        is_decode=True,
    )
    actual = model(
        torch.tensor([42, 7], device=device), torch.tensor([0, 0], device=device), plan, padded
    )
    _assert_lossless(expected, actual)
    assert torch.count_nonzero(padded.pool[:, :, 32:]).item() == 0


@torch.inference_mode()
def test_paged_decode_equals_static_cache(
    checkpoint: tuple[ModelConfig, dict[str, Tensor], Qwen3Model],
) -> None:
    """Paged decoding matches static attention on the same token prefixes."""
    model = checkpoint[2]
    prompts = load_oracle(Path("results")).prompts[:3]
    tokens, expected = _rollout(model, prompts, 64)
    _, actual = _rollout(model, prompts, 64, paged=True, forced=tokens)
    _assert_lossless(expected, actual)


@torch.inference_mode()
def test_mixed_prefill_and_decode_matches_separate_steps(
    checkpoint: tuple[ModelConfig, dict[str, Tensor], Qwen3Model],
) -> None:
    """Mixed chunked prefill and decode retain independent causal histories."""
    model = checkpoint[2]
    prompts = load_oracle(Path("results")).prompts
    a = [*prompts[0][:8], 42, 43]
    b = (prompts[-1] * 301)[:300]
    model.options = ModelOptions(attn_backend="triton")

    def run(mixed: bool) -> list[Tensor]:
        cache = PagedKVCache(model.config, torch.device("cuda"), 64)
        outputs = []
        batches = [([0], [a[:8]]), ([8, 0], [[a[8]], b[:150]]), ([9, 150], [[a[9]], b[150:]])]
        if not mixed:
            batches = [([0, 0], [a[:8], b[:150]]), ([8, 150], [[a[8]], b[150:]]), ([9], [[a[9]]])]
        for pasts, sequences in batches:
            lengths = [len(s) for s in sequences]
            ids = torch.tensor([t for s in sequences for t in s], device="cuda")
            positions = torch.tensor(
                [p + j for p, s in zip(pasts, sequences, strict=True) for j in range(len(s))],
                device="cuda",
            )
            outputs.append(model(ids, positions, _plan(pasts, lengths, paged=True), cache).cpu())
        return outputs

    mixed, separate = run(True), run(False)
    _assert_lossless(
        torch.stack([separate[0][0], separate[1][0], separate[1][1], separate[2][0]]),
        torch.stack([mixed[0][0], mixed[1][0], mixed[2][1], mixed[2][0]]),
    )


@pytest.mark.parametrize(
    "fusions",
    [
        frozenset({"rmsnorm"}),
        frozenset({"qknorm_rope"}),
        frozenset({"swiglu"}),
        frozenset({"rmsnorm", "qknorm_rope", "swiglu"}),
    ],
)
@torch.inference_mode()
def test_each_fusion_preserves_tokens(
    checkpoint: tuple[ModelConfig, dict[str, Tensor], Qwen3Model], fusions: frozenset[str]
) -> None:
    """Each fusion reproduces the baseline distribution over decode prefixes."""
    model = checkpoint[2]
    prompts = load_oracle(Path("results")).prompts[:2]
    model.options = ModelOptions()
    tokens, expected = _rollout(model, prompts, 16)
    model.options = ModelOptions(fusions=fusions)  # type: ignore[arg-type]
    _, actual = _rollout(model, prompts, 16, forced=tokens)
    _assert_lossless(expected, actual)


@torch.inference_mode()
def _quality(model: Qwen3Model, reference: Qwen3Model) -> tuple[float, float, float]:
    oracle = load_oracle(Path("results"))
    reference.options = ModelOptions()
    expected = _forward(reference, oracle.prompts[:2])
    actual = _forward(model, oracle.prompts[:2])
    kl = kl_divergence(expected, actual)
    del expected, actual
    short = [prompt[:8] for prompt in oracle.prompts]
    expected = _forward(reference, short)
    actual = _forward(model, short)
    agreement = (expected.argmax(-1) == actual.argmax(-1)).float().mean().item()
    del expected, actual

    def logits(scored_model: Qwen3Model, ids: Tensor) -> Tensor:
        ids = ids.flatten().to("cuda")
        positions = torch.arange(ids.numel(), device="cuda")
        plan = AttentionPlan(
            torch.zeros(1, dtype=torch.long, device="cuda"),
            torch.tensor([ids.numel()], device="cuda"),
            torch.tensor([0, ids.numel()], device="cuda"),
            positions,
            is_decode=False,
        )
        return scored_model(ids, positions, plan, NoKVCache()).cpu()

    tokens = oracle.wikitext_tokens[: 8 * 2048]
    assert tokens.numel() == 8 * 2048
    baseline_ppl = perplexity(lambda ids: logits(reference, ids), tokens)
    ppl = perplexity(lambda ids: logits(model, ids), tokens)
    report = check_lossy(ppl, kl, baseline_ppl)
    assert report.passed, report.detail
    print(
        f"INT4 {model.options.int4_method} group={model.options.int4_group_size}: "
        f"perplexity={ppl:.6f}, BF16 perplexity={baseline_ppl:.6f}, "
        f"mean KL={kl:.6f}, top-1 agreement={agreement:.6f}"
    )
    return ppl, kl, agreement


@pytest.mark.parametrize("group_size", [128, 64])
@torch.inference_mode()
def test_int4_triton_passes_lossy_gate_and_reports_agreement(
    checkpoint: tuple[ModelConfig, dict[str, Tensor], Qwen3Model],
    group_size: int,
) -> None:
    """Round-to-nearest INT4 satisfies the lossy quality gate."""
    cfg, weights, model = checkpoint
    quantized = Qwen3Model(
        cfg, weights, ModelOptions(quant="int4_triton", int4_group_size=group_size)
    )
    _quality(quantized, model)


@torch.inference_mode()
def test_int4_naive_equals_int4_triton_logits(
    checkpoint: tuple[ModelConfig, dict[str, Tensor], Qwen3Model],
) -> None:
    """Both implementations consume the same quantized weights."""
    cfg, weights, _ = checkpoint
    prompts = [p[:8] for p in load_oracle(Path("results")).prompts[:2]]
    model = Qwen3Model(cfg, weights, ModelOptions(quant="int4_naive"))
    expected = _forward(model, prompts)
    for layer in model.layers:
        for module in layer.modules():
            from pocketserve.model.layers import Linear

            if isinstance(module, Linear):
                module.quant = "int4_triton"
    actual = _forward(model, prompts)
    assert (actual - expected).abs().max().item() < 0.5


@pytest.mark.parametrize("group_size", [128, 64])
@torch.inference_mode()
def test_awq_is_not_worse_than_round_to_nearest(
    checkpoint: tuple[ModelConfig, dict[str, Tensor], Qwen3Model],
    group_size: int,
) -> None:
    """Calibration should not increase mean prefill KL on the calibration prompts."""
    cfg, weights, model = checkpoint
    prompts = load_oracle(Path("results")).prompts[:2]
    model.options = ModelOptions()
    expected = _forward(model, prompts)
    rtn = Qwen3Model(cfg, weights, ModelOptions(quant="int4_triton", int4_group_size=group_size))
    rtn_logits = _forward(rtn, prompts)
    rtn_kl = kl_divergence(expected, rtn_logits)
    del rtn, rtn_logits
    awq = Qwen3Model(
        cfg,
        weights,
        ModelOptions(
            quant="int4_triton",
            int4_group_size=group_size,
            int4_method="awq",
            calibration_prompts=tuple(prompts),
        ),
    )
    awq_logits = _forward(awq, prompts)
    assert kl_divergence(expected, awq_logits) <= rtn_kl
    del expected, awq_logits
    _quality(awq, model)


@torch.inference_mode()
def test_compile_preserves_tokens(
    checkpoint: tuple[ModelConfig, dict[str, Tensor], Qwen3Model],
) -> None:
    """Lazy Inductor compilation preserves decode logits."""
    cfg, weights, model = checkpoint
    prompts = load_oracle(Path("results")).prompts[:2]
    model.options = ModelOptions()
    tokens, expected = _rollout(model, prompts, 16)
    compiled = Qwen3Model(cfg, weights, ModelOptions(compile="inductor"))
    assert compiled.compile_time_s is None
    _, actual = _rollout(compiled, prompts, 16, forced=tokens)
    assert compiled.compile_time_s is not None and compiled.compile_time_s > 0
    _assert_lossless(expected, actual)


@torch.inference_mode()
def test_compiled_int4_and_fusions_work_together(
    checkpoint: tuple[ModelConfig, dict[str, Tensor], Qwen3Model],
) -> None:
    """Compiled decode works with the cumulative INT4 and fusion configuration."""
    cfg, weights, _ = checkpoint
    model = Qwen3Model(
        cfg,
        weights,
        ModelOptions(quant="int4_triton", fusions=frozenset({"rmsnorm", "qknorm_rope", "swiglu"})),
    )
    prompts = load_oracle(Path("results")).prompts[:1]
    tokens, expected = _rollout(model, prompts, 3)
    model.options = replace(model.options, compile="inductor")
    _, actual = _rollout(model, prompts, 3, forced=tokens)
    _assert_lossless(expected, actual)


def test_compiled_model_rejects_recompile_fallback(
    checkpoint: tuple[ModelConfig, dict[str, Tensor], Qwen3Model],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every compiled forward runs with Dynamo's fail-on-limit policy enabled."""
    cfg, weights, _ = checkpoint
    compiled = Qwen3Model(cfg, weights, ModelOptions(compile="inductor"))

    def fake_compile(fn, **kwargs):
        def guarded(*args):
            if torch._dynamo.config.fail_on_recompile_limit_hit:
                raise RuntimeError("recompile limit reached")
            return fn(*args)

        return guarded

    monkeypatch.setattr(torch, "compile", fake_compile)
    with (
        torch._dynamo.config.patch(fail_on_recompile_limit_hit=False),
        pytest.raises(RuntimeError, match="recompile limit"),
    ):
        _forward(compiled, [[1, 2]])


def test_bytes_per_decode_token_drops_with_int4(
    checkpoint: tuple[ModelConfig, dict[str, Tensor], Qwen3Model],
) -> None:
    """The memory traffic estimate accounts for compressed projections."""
    cfg, weights, model = checkpoint
    quantized = Qwen3Model(cfg, weights, ModelOptions(quant="int4_triton"))
    assert quantized.bytes_per_decode_token() < model.bytes_per_decode_token() * 0.45
