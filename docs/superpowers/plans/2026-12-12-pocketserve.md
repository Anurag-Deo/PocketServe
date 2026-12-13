# PocketServe Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the PocketServe engine and run every ablation stage, so that `results/` holds all measurements and `viz/generate_blog_assets.py` regenerates every table and figure for the README and the blog post.

**Architecture:** One `Qwen3Model` (PyTorch, with Triton kernels behind flags) is driven by one `LLMEngine` whose behaviour is set entirely by `EngineConfig`. A benchmark CLI maps each stage ID to a configuration and a workload, gates the result, and appends one JSON line. Subagents write independent pieces in parallel; every GPU command holds one lock, so measurements queue.

**Tech Stack:** Python 3.13, PyTorch 2.15.0, Triton 3.9.0, safetensors, tokenizers, pynvml, matplotlib, pytest, ruff, pyright. Hugging Face `transformers` and `datasets` only for building the golden oracle.

**Spec:** `docs/superpowers/specs/2026-12-12-pocketserve-design.md`

## Global Constraints

- The repository is `/home/anurag/PocketServe` inside WSL2 (Ubuntu 24.04). From Windows it is `\\wsl.localhost\Ubuntu\home\anurag\PocketServe`.
- Every command runs inside WSL: `wsl -d Ubuntu -- bash -lc 'cd ~/PocketServe && <command>'`. Edit files through the `\\wsl.localhost\Ubuntu\home\anurag\PocketServe\...` path.
- Versions pinned in `pyproject.toml`: Python 3.13, `torch==2.15.0`, `triton==3.9.0`. Only the integrator edits `pyproject.toml`.
- `./check.sh` (ruff format, ruff check, pyright, pytest) is green at the end of every task.
- Code standard (spec section 12): docstring on every module, class and public function; full type hints; no dead code, no debugging leftovers, no `TODO`, no silent fallbacks.
- Every command or test that uses the GPU runs inside `pocketserve.gpu_lock()` (contract C8).
- Tests that need the GPU are marked `@pytest.mark.gpu`.
- Subagents do not commit. The integrator commits each task by its file paths when its checks pass.
- Nothing is measured on a GPU other than the owner's unless the result line says so in `gpu_name`.

## Shared contracts

Later tasks use these names exactly. A task that owns a contract may add private helpers and may add fields with defaults; it may not rename or remove what is listed.

**C1 `src/pocketserve/config.py`**

```python
KVMode = Literal["none", "static", "static_cat", "paged"]
AttnBackend = Literal["eager", "sdpa", "triton"]
QuantMode = Literal["bf16", "int4_naive", "int4_triton", "fp8"]
KvDtype = Literal["bf16", "fp8", "int8"]
Fusion = Literal["rmsnorm", "qknorm_rope", "swiglu"]
SchedulerKind = Literal["single", "static", "continuous"]

@dataclass(frozen=True)
class ModelConfig:
    model_id: str; hidden_size: int; num_layers: int; num_query_heads: int
    num_kv_heads: int; head_dim: int; intermediate_size: int; vocab_size: int
    rms_norm_eps: float; rope_theta: float; tie_word_embeddings: bool
    @classmethod
    def from_pretrained(cls, model_dir: Path) -> ModelConfig   # reads config.json; head_dim falls back to hidden_size // num_query_heads
    @property
    def kv_bytes_per_token(self) -> int                        # 2 * layers * kv_heads * head_dim * 2 (BF16)

@dataclass(frozen=True)
class EngineConfig:
    model_id: str = "Qwen/Qwen3-1.7B"
    kv_cache: KVMode = "static"
    attn_backend: AttnBackend = "sdpa"
    compile: Literal["none", "inductor"] = "none"
    cuda_graph: bool = False
    triton_fusions: frozenset[Fusion] = frozenset()
    quant: QuantMode = "bf16"
    int4_group_size: int = 128
    int4_method: Literal["rtn", "awq"] = "rtn"
    kv_dtype: KvDtype = "bf16"
    block_size: int = 16
    scheduler: SchedulerKind = "single"
    prefix_cache: bool = False
    chunked_prefill: bool = False
    max_num_batched_tokens: int = 512
    spec_decode: bool = False
    draft_model_id: str = "Qwen/Qwen3-0.6B"
    spec_k: int = 4
    max_batch_size: int = 32
    max_seq_len: int = 4096
    kv_pool_fraction: float = 0.85
    def validate(self) -> None        # raises ValueError naming the conflicting flags
    @classmethod
    def for_stage(cls, stage_id: str) -> EngineConfig

def load_stage_configs(configs_dir: Path) -> dict[str, EngineConfig]
```

Validation rules: `kv_cache="none"` requires `scheduler="single"`; `scheduler="continuous"`, `spec_decode`, `chunked_prefill` or `prefix_cache` each require `kv_cache="paged"`; `paged` requires `attn_backend="triton"`; `kv_dtype != "bf16"` requires `paged`; `chunked_prefill` requires `scheduler="continuous"`; `compile != "none"` excludes `attn_backend="eager"` and `quant="int4_naive"`; `spec_k >= 1`.

**Stage IDs** (keys of `configs/ablations_track_a.yaml` and `ablations_track_b.yaml`, each a mapping of flag names to values):

| ID | Configuration on top of the one above it in its ladder |
|---|---|
| A0 | `kv_cache: none`, `attn_backend: eager` |
| A1 | `kv_cache: static`, `attn_backend: eager` |
| A2 | `attn_backend: sdpa` |
| A3 | `compile: inductor` |
| A4 | `cuda_graph: true` |
| A5 | `triton_fusions: [rmsnorm, qknorm_rope, swiglu]` |
| A5A, A5B, A5C | A4 plus exactly one of the three fusions |
| A6n | A5 with `quant: int4_naive` and `compile: none` (Inductor is not traced through the unpack-then-matmul path) |
| A6 | A5 with `quant: int4_triton` |
| A6c | A5 with `quant: fp8` |
| A7 | A5 with `kv_cache: paged`, `attn_backend: triton`, `kv_dtype: fp8` |
| A6p | A6 with `kv_cache: paged`, `attn_backend: triton` |
| A12 | A6p with `spec_decode: true` |
| B8 | static KV cache, SDPA, `scheduler: static`, `max_batch_size: 8` |
| B9 | B8 with `kv_cache: paged`, `attn_backend: triton` |
| B10 | B9 with `scheduler: continuous`, `cuda_graph: true` |
| B11a | B10 with `prefix_cache: true` |
| B11b | B11a with `chunked_prefill: true` |
| BMAX | B11b with `quant: int4_triton`, `kv_dtype: fp8` |

**C1b `src/pocketserve/hub.py`** (exists from Task 1)

```python
def resolve_model_dir(model_id: str) -> Path          # snapshot_download, cached under the Linux home
def load_eos_ids(model_dir: Path) -> frozenset[int]   # generation_config.json eos_token_id (int or list)
def load_tokenizer(model_dir: Path) -> Tokenizer      # tokenizers.Tokenizer.from_file
```

**C2 `src/pocketserve/weights.py`**

```python
def load_weights(model_dir: Path, device: torch.device, fuse_projections: bool = True) -> dict[str, Tensor]
    # fuse_projections=False keeps q_proj, k_proj, v_proj, gate_proj, up_proj under their checkpoint names
```

Keys follow the checkpoint names, with two fusions: `model.layers.{i}.self_attn.qkv_proj.weight` is `[(num_query_heads + 2 * num_kv_heads) * head_dim, hidden_size]`, query rows first, then key rows, then value rows; `model.layers.{i}.mlp.gate_up_proj.weight` is `[2 * intermediate_size, hidden_size]`, gate rows first. `lm_head.weight` is always present (the embedding tensor when tied). All tensors are BF16 on `device`.

**C3 `src/pocketserve/model/`**

```python
# layers.py
class Linear(nn.Module):            # BF16 in wave 1; INT4 and FP8 variants added by Task 10 and Task 16
    def __init__(self, weight: Tensor) -> None
    def forward(self, x: Tensor) -> Tensor          # [..., in] -> [..., out]
def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor
def qk_norm_rope(q: Tensor, k: Tensor, q_norm_weight: Tensor | None, k_norm_weight: Tensor | None,
                 positions: Tensor, theta: float, eps: float) -> tuple[Tensor, Tensor]
def swiglu(gate_up: Tensor) -> Tensor

# attention.py
@dataclass(frozen=True)
class AttentionPlan:
    """What attention needs to know about one forward pass. Tokens of all sequences are packed along axis 0."""
    past_lens: Tensor                # [num_seqs] int64, tokens already in the cache per sequence
    tok_lens: Tensor                 # [num_seqs] int64, new tokens per sequence in this pass
    cu_seqlens: Tensor               # [num_seqs + 1] int64, start offset of each sequence in the packed tokens
    logit_positions: Tensor          # [num_logits] int64, packed positions whose hidden state gets the output projection
    cache_rows: Tensor | None = None # static cache: [num_seqs] int64 row per sequence; None for "none" and "paged"
    block_tables: Tensor | None = None   # paged: [num_seqs, max_blocks] int32
    slot_mapping: Tensor | None = None   # paged: [num_tokens] int64 flat pool slot per packed token; -1 = padding token, never stored
    is_decode: bool | None = None        # True when every sequence has one new token; None = infer (graph callers must set it)
    @property
    def num_tokens(self) -> int

# kv_cache.py (Task 2); each class below has these three methods
class NoKVCache: __init__(self) -> None
class StaticKVCache: __init__(self, config: ModelConfig, device: torch.device, max_batch_size: int, max_seq_len: int, concat: bool = False) -> None   # concat=True is the torch.cat comparison variant
    def reset(self) -> None
    def store(self, layer: int, k: Tensor, v: Tensor, plan: AttentionPlan) -> None        # k, v: [num_tokens, kv_heads, head_dim]
    def attention(self, q: Tensor, k: Tensor, v: Tensor, layer: int, plan: AttentionPlan, backend: AttnBackend) -> Tensor   # -> [num_tokens, query_heads, head_dim]
# paged_cache.py (Task 6); same three methods, backend is always "triton"
class PagedKVCache: __init__(self, config: ModelConfig, device: torch.device, num_blocks: int, dtype: torch.dtype = torch.bfloat16) -> None
    @property
    def num_blocks(self) -> int

# qwen3.py
@dataclass(frozen=True)
class ModelOptions:
    fusions: frozenset[Fusion] = frozenset()
    quant: QuantMode = "bf16"
    int4_group_size: int = 128
    attn_backend: AttnBackend = "sdpa"
    fuse_projections: bool = True
    @classmethod
    def from_engine(cls, config: EngineConfig) -> ModelOptions

class Qwen3Model(nn.Module):
    def __init__(self, config: ModelConfig, weights: dict[str, Tensor], options: ModelOptions = ModelOptions()) -> None
    def forward(self, input_ids: Tensor, positions: Tensor, plan: AttentionPlan, kv: KVCache) -> Tensor
        # input_ids, positions: [num_tokens] int64; returns float32 logits [len(plan.logit_positions), vocab_size]
    def bytes_per_decode_token(self) -> int   # bytes of weight data read for one decode token
```

**C4 `src/pocketserve/kernels/` (Triton wrappers; each file also defines the kernel's launch parameters)**

```python
# rmsnorm_triton.py
def fused_add_rmsnorm(x: Tensor, residual: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]   # (normed, new_residual)
# qknorm_rope_triton.py
def qknorm_rope_fused(q: Tensor, k: Tensor, q_norm_weight: Tensor | None, k_norm_weight: Tensor | None,
                      positions: Tensor, theta: float, eps: float) -> tuple[Tensor, Tensor]           # q [T, qh, hd], k [T, kh, hd]
# swiglu_triton.py
def swiglu_fused(gate_up: Tensor) -> Tensor                                                           # [T, 2 * inter] -> [T, inter]
# w4a16_gemv_triton.py  (Task 5)
def int4_matmul(x: Tensor, weight: PackedInt4) -> Tensor                                              # [M, k] -> [M, n], BF16
# kv_cache_triton.py   (Task 6)
def store_paged(kv_pool: Tensor, layer: int, k: Tensor, v: Tensor, slot_mapping: Tensor) -> None
   # kv_pool: [layers, 2, num_blocks, block_size, kv_heads, head_dim]; slot k = flat index into one layer's [2, num_blocks * block_size, kv_heads, head_dim] view
# paged_attn_triton.py (Task 6)
def paged_decode_attention(q: Tensor, k_cache: Tensor, v_cache: Tensor, block_tables: Tensor, seq_lens: Tensor) -> Tensor
   # q [B, qh, hd]; k_cache, v_cache [num_blocks, block_size, kh, hd] for one layer; block_tables [B, max_blocks] int32; seq_lens [B] int64 -> [B, qh, hd]
def paged_prefill_attention(q: Tensor, k_cache: Tensor, v_cache: Tensor, block_tables: Tensor, past_lens: Tensor, cu_seqlens: Tensor) -> Tensor
   # q [T, qh, hd]; -> [T, qh, hd]; token j of sequence s attends to all cached tokens plus tokens of s up to j
```

**C5 `src/pocketserve/quant/pack_int4.py` (Task 5)**

```python
@dataclass(frozen=True)
class PackedInt4:
    """A [n, k] matrix as 4-bit values: packed int32 [n, k // 8] (value i of a word in bits 4*i..4*i+3),
    per-group FP16 scales and zero-points [n, k // group_size]. A value decodes to (nibble - zero_point) * scale."""
    packed: Tensor; scales: Tensor; zero_points: Tensor; group_size: int
    activation_scale: Tensor | None = None   # AWQ: one factor per input channel; the matmul scales activations by it (default None)
    @property
    def shape(self) -> tuple[int, int]
def pack_int4(weight: Tensor, group_size: int, search_scale: Tensor | None = None) -> PackedInt4   # search_scale None = round-to-nearest
def unpack_int4(weight: PackedInt4) -> Tensor                                                     # [n, k] BF16
def awq_search_scale(weight: Tensor, activations: Tensor, group_size: int = 128) -> Tensor    # [k]; ranks candidates with the group size used for packing
```

**C6 `src/pocketserve/serving/block_manager.py` (Task 7), pure Python**

```python
class OutOfBlocksError(Exception): ...
@dataclass(frozen=True)
class PrefixCacheStats: queried_blocks: int; hit_blocks: int
class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, prefix_cache: bool = False) -> None
    @property
    def num_free_blocks(self) -> int
    def can_allocate(self, num_tokens: int) -> bool
    def allocate(self, seq_id: int, token_ids: Sequence[int]) -> list[int]       # block table; prefix cache reuses matching full blocks
    def append_tokens(self, seq_id: int, token_ids: Sequence[int], cacheable: bool = True) -> list[int]
    # new block table; raises OutOfBlocksError; cacheable=False (draft tokens awaiting verification): full blocks are not hashed, so never shared
def commit(self, seq_id: int, num_tokens: int) -> None        # hash every full block below num_tokens that is not hashed yet
def mark_computed(self, seq_id: int, num_tokens: int) -> None   # after the forward pass: KV of the first num_tokens exists; only then may others reuse the blocks
def computed_prefix(self, seq_id: int) -> int   # leading tokens whose KV other sequences already computed (reused complete blocks); 0 when caching is off
def truncate(self, seq_id: int, new_len: int) -> list[int]    # drop tokens past new_len; returns new block table
    # into a block shared with another sequence: ValueError; into a block hashed only by this sequence: remove its hash
    def free(self, seq_id: int) -> None
    def block_table(self, seq_id: int) -> list[int]
    def slot_mapping(self, seq_id: int, start: int, num_tokens: int) -> list[int] # flat slots (C4 layout)
    def allocated_slots(self) -> int; def live_tokens(self) -> int; def cache_stats(self) -> PrefixCacheStats
```

**C7 `src/pocketserve/eval/` (Task 3)**

```python
# correctness.py
@dataclass(frozen=True)
class Oracle:
    prompts: list[list[int]]; prefill_logits: Tensor   # [8, vocab] float32, last prompt position
    greedy_tokens: Tensor                              # [8, 64] int64
    step_top_ids: Tensor                               # [8, 64, 16] int64: 16 highest IDs of the distribution that produced token j, per step j
    step_top_logits: Tensor                            # [8, 64, 16] float32: their logits, descending
    wikitext_ppl: float; wikitext_tokens: Tensor       # [N] int64, WikiText-2 test split
def oracle_path(results_dir: Path) -> Path             # results/oracle/oracle.pt
def build_oracle(model_id: str, results_dir: Path) -> Oracle   # Hugging Face transformers; command: uv run --group oracle python -m pocketserve.eval.correctness --build-oracle
def load_oracle(results_dir: Path) -> Oracle
@dataclass(frozen=True)
class GateReport: passed: bool; exact_match_pct: float; max_logit_diff: float; near_ties: int; detail: str
def check_lossless(tokens: Tensor, step_logits: Tensor, oracle: Oracle) -> GateReport
    # tokens [8, n <= 64]; step_logits [8, n, vocab] float32: the stage's logits for each generated token. Rule in spec 7.6,
    # with margin = oracle top-1 minus top-2 at the diverging step and noise = largest logit difference over the oracle's 16 IDs on steps 0..j
# quality.py
def perplexity(model_fn: Callable[[Tensor], Tensor], tokens: Tensor, window: int = 2048) -> float
   # model_fn(ids [1, L] int64) -> log-softmax probabilities [L, vocab] float32; non-overlapping windows; predicts positions 1..L-1
def kl_divergence(logits_p: Tensor, logits_q: Tensor) -> float                          # mean over rows of KL(p || q)
def check_lossy(ppl: float, kl: float, oracle_ppl: float) -> GateReport                  # spec 7.6: ppl < 2 * oracle_ppl and kl < 1.0
```

**C8 `src/pocketserve/runtime.py` (Task 8)**

```python
LOCK_PATH = Path.home() / ".cache" / "pocketserve" / "gpu.lock"
@contextmanager
def gpu_lock(lock_path: Path = LOCK_PATH) -> Iterator[None]
@dataclass(frozen=True)
class GpuSample: clock_mhz: int; power_w: float; temp_c: int; used_memory_mib: int
def sample_gpu() -> GpuSample
@dataclass
class ResultLine:   # every key of spec 8.3 is a field; optional ones default to None and are omitted from the JSON
    stage_id: str; track: Literal["A", "B"]; config_flags: dict[str, object]; cumulative: bool
    run_id: str; timestamp: str; gpu_name: str; driver_version: str; torch_version: str; triton_version: str
    sdpa_backend: str | None = None; prompt_len: int | None = None; gen_len: int | None = None
    batch_size: int | None = None; num_requests: int | None = None; ttft_ms: float | None = None
    e2e_p99_ms: float | None = None    # 99th percentile of arrival-to-completion latency (TTFT plus inter-token gaps)
    first_to_last_p99_ms: float | None = None   # 99th percentile of first-token-to-last-token latency
    output_tok_s: float | None = None  # generated tokens per second over the workload's wall time
    tpot_p50_ms: float | None = None; tpot_p99_ms: float | None = None; itl_p99_ms: float | None = None
    decode_tok_s: float | None = None; total_tok_s: float | None = None; mbu_pct: float | None = None
    peak_vram_mb: float | None = None; wasted_kv_pct: float | None = None
    max_concurrent_requests: int | None = None; cpu_sched_p50_ms: float | None = None
    cpu_sched_p99_ms: float | None = None; compile_time_s: float | None = None
    gpu_clock_mhz: dict[str, int] | None = None; gpu_power_w: float | None = None; gpu_temp_c: int | None = None
    throttled: bool = False; wikitext_ppl: float | None = None; kl_to_oracle: float | None = None
    exact_match_pct: float | None = None; spec_acceptance_rate: float | None = None
    prefix_cache_hit_pct: float | None = None; num_kv_blocks: int | None = None
    pool_free_vram_mb: float | None = None; variant: dict[str, object] | None = None
    weights_mb: float | None = None; kv_cache_mb: float | None = None; kv_live_mb: float | None = None
    # weights read per decode token; all KV storage allocated (static cache or paged pool); KV storage holding live tokens
    itl_timeline_ms: list[float] | None = None; passed_gate: bool | None = None; notes: str = ""
    # passed_gate: None = not evaluated (external reference), False = a measured failure
    def to_dict(self) -> dict[str, object]
def new_run_id() -> str
def write_result(line: ResultLine, results_dir: Path) -> Path   # appends to results/track_a.jsonl or track_b.jsonl
def load_hardware(results_dir: Path) -> Hardware                # results/hardware.json
@dataclass(frozen=True)
class Hardware: gpu_name: str; copy_bandwidth_gbs: float; bf16_tflops: float; fp8_tflops: float | None
                scaled_mm_supported: bool; sdpa_backends: list[str]; sdpa_default_kernel: str; triton_version: str
                sdpa_decode_kernel: str     # kernel of the one-token decode; sdpa_default_kernel describes the causal prefill
                bf16_weight_bytes: int; int4_weight_bytes: int            # weight bytes read per decode token, for Qwen3-1.7B
                roofline_bf16_tok_s: float; roofline_int4_tok_s: float    # copy bandwidth divided by each
class StepTimer:   # per-step GPU time (CUDA events) and host scheduler time
    def measure(self, host_fn: Callable[[], T], gpu_fn: Callable[[], T2]) -> tuple[T, T2]
    def gpu_ms(self) -> list[float]; def host_ms(self) -> list[float]
```

**C9 `src/pocketserve/serving/` (Task 11; `speculative.py` is Task 14)**

```python
# sampling.py
@dataclass(frozen=True)
class SamplingParams: temperature: float = 0.0; top_k: int = 0; top_p: float = 1.0; max_new_tokens: int = 256
def sample(logits: Tensor, params: SamplingParams, generator: torch.Generator) -> Tensor   # [n, vocab] -> [n] int64; temperature 0 is greedy
def probabilities(logits: Tensor, params: SamplingParams) -> Tensor                        # [n, vocab], after temperature, top-k and top-p
# request.py
class RequestState(Enum): WAITING, RUNNING, FINISHED
@dataclass
class Request: request_id: int; prompt_ids: list[int]; params: SamplingParams; arrival_step: int = 0
             state: RequestState = WAITING; output_ids: list[int] = field(default_factory=list)
             token_steps: list[int] = field(default_factory=list)   # step index of each output token
             finish_reason: str | None = None                       # "stop" (end-of-sequence) or "length"
# engine.py
@dataclass(frozen=True)
class Generation: request_id: int; token_ids: list[int]; finish_reason: str; ttft_ms: float; itl_ms: list[float]
@dataclass(frozen=True)
class KvStats: num_blocks: int; allocated_slots: int; live_tokens: int; wasted_pct: float; cache_hit_pct: float | None
@dataclass(frozen=True)
class RunResult: generations: list[Generation]; step_gpu_ms: list[float]; scheduler_ms: list[float]
                 peak_memory_bytes: int; kv: KvStats; num_waiting_at_end: int
class LLMEngine:
    def __init__(self, config: EngineConfig, eos_ids: frozenset[int], device: torch.device | None = None) -> None
    def generate(self, prompts: Sequence[Sequence[int]], params: SamplingParams | Sequence[SamplingParams] = SamplingParams(),
                 arrival_steps: Sequence[int] | None = None, warmup_steps: int = 0) -> RunResult
    def max_concurrent_requests(self, prompt_len: int, gen_len: int) -> int   # largest batch that fits without running out of blocks
```

**C10 `src/pocketserve/serving/speculative.py` (Task 14)**

```python
class SpeculativeDecoder:
    def __init__(self, config: EngineConfig, eos_ids: frozenset[int], device: torch.device | None = None) -> None
    def generate(self, prompts: Sequence[Sequence[int]], params: SamplingParams | Sequence[SamplingParams] = SamplingParams()) -> SpecResult
@dataclass(frozen=True)
class SpecResult: generations: list[Generation]; step_gpu_ms: list[float]; scheduler_ms: list[float]
                 peak_memory_bytes: int; kv: KvStats; accepted_per_step: list[float]; num_draft_tokens: int; num_accepted_tokens: int
```

---

## Wave 0

### Task 1: Environment

**Files:** Create: `pyproject.toml`, `.python-version`, `.gitignore`, `.gitattributes`, `check.sh`, `src/pocketserve/__init__.py`

- [x] **Step 1:** `uv sync --all-groups` resolves torch 2.15.0 and triton 3.9.0 on Python 3.13.
- [ ] **Step 2:** Verify the GPU is visible to Triton on `sm_120`: a 12-line throwaway script that adds two float32 vectors with a Triton kernel and checks the result; delete it afterwards. Command: `uv run python <script>`. Expected: `True`.
- [ ] **Step 3:** Add `src/pocketserve/hub.py` (C1b) and `tests/test_smoke.py` (`test_version_is_defined`: `pocketserve.__version__ == "0.1.0"`; `test_resolve_model_dir_downloads_config`: `Qwen/Qwen3-0.6B` resolves to a directory containing `config.json`). `./check.sh`; expected: all four checks exit 0.
- [ ] **Step 4:** Commit `pyproject.toml uv.lock .python-version .gitignore .gitattributes check.sh src/pocketserve/ docs/`.

## Wave 1: independent pieces (Tasks 2 to 9 run in parallel; no two of them edit the same file)

### Task 2: Core model (A0 to A2)

**Files:** Create: `src/pocketserve/config.py`, `src/pocketserve/weights.py`, `src/pocketserve/model/__init__.py`, `model/layers.py`, `model/attention.py`, `model/kv_cache.py`, `model/qwen3.py`, `configs/ablations_track_a.yaml`, `configs/ablations_track_b.yaml`; Test: `tests/test_config.py`, `tests/test_weights.py`, `tests/model/test_layers.py`, `tests/model/test_kv_cache.py`, `tests/model/test_qwen3.py`

**Consumes:** C1, C2, C3, C7 (`load_oracle`).

- [ ] **Step 1:** Write failing tests:
  - `test_config.py`: `test_model_config_matches_qwen3_1_7b` (28 layers, hidden 2048, 16 and 8 heads, head_dim 128, intermediate 6144, vocab 151936, tied); `test_draft_head_dim_is_not_hidden_over_heads` (0.6B: head_dim 128, hidden 1024); `test_every_stage_id_has_a_config` (all 21 IDs from the stage table, and A4 has `compile == "inductor"` and `cuda_graph`); `test_invalid_flag_combinations_are_rejected` (each rule after the stage table raises `ValueError`).
  - `test_weights.py` (CPU, loads both models once through a module fixture): `test_fused_qkv_rows` (query rows equal `q_proj`, then `k_proj`, then `v_proj`); `test_fused_gate_up_rows`; `test_tied_lm_head_shares_storage_with_embedding` (1.7B).
  - `test_layers.py` (gpu): `test_qk_norm_rope_matches_manual_computation` (float64 manual norm then rotation at positions 0, 1, 1500, 4000; max diff < 1e-4 in float32); `test_rms_norm_matches_manual`; `test_swiglu_matches_manual`.
  - `test_kv_cache.py` (gpu): `test_static_cache_equals_full_attention` (random q, k, v, 3 sequences of lengths 7, 1, 40; extend in two passes; result equals one full causal pass, max diff < 1e-3); `test_concat_variant_equals_preallocated`; `test_reset_clears_cache` (attention after reset equals no context).
  - `test_qwen3.py` (gpu): `test_greedy_tokens_match_oracle` (all 64 tokens on the 8 oracle prompts, static cache and SDPA); `test_cache_less_decoding_matches_static_cache` (32 tokens on 2 prompts, `kv_cache="none"`); `test_eager_and_sdpa_choose_same_tokens` (32 tokens on 3 prompts).
- [ ] **Step 2:** Run `uv run pytest tests/test_config.py -q`; expected: FAIL, module `pocketserve.config` missing.
- [ ] **Step 3:** Implement C1 with the stage YAML files.
- [ ] **Step 4:** Implement C2. Both models are downloaded on first use into the Hugging Face cache under the Linux home.
- [ ] **Step 5:** Implement C3: `layers.py` (eager torch operations), `attention.py`, `kv_cache.py` (`NoKVCache`, `StaticKVCache`), `qwen3.py`. Prefill with SDPA uses `is_causal=True` on the new tokens; decode gathers the cached keys and values. `NoKVCache` runs one full causal pass over the whole sequence each step.
- [ ] **Step 6:** Run `uv run pytest tests -q`; expected: PASS. If `results/oracle/oracle.pt` does not exist when Step 6 reaches `test_greedy_tokens_match_oracle`, run `uv run --group oracle python -m pocketserve.eval.correctness --build-oracle` (Task 3 runs in parallel and writes the same file atomically).
- [ ] **Step 7:** `./check.sh` green. Integrator commits Task 2's files.

### Task 3: Oracle, quality metrics and prompt files

**Files:** Create: `src/pocketserve/eval/__init__.py`, `eval/correctness.py`, `eval/quality.py`, `benchmarks/prompts/oracle_prompts.jsonl`, `benchmarks/prompts/spec_code.jsonl`, `spec_qa.jsonl`, `spec_creative.jsonl`; Test: `tests/eval/test_correctness.py`, `tests/eval/test_quality.py`

**Consumes:** C1b.

- [ ] **Step 1:** Prompt files. `oracle_prompts.jsonl`: 8 objects `{"name", "text"}`: three short (one sentence each), two Python (ask for a function), two mathematics (one word problem, one proof sketch), one long context of about 2,000 tokens (a technical essay with a question at its end). Each spec file: 8 prompts of its domain (Python code, technical question answering, creative writing), each asking for at least 300 tokens of output.
- [ ] **Step 2:** Failing tests. `test_correctness.py`: `test_matching_tokens_pass` (64 equal tokens, equal logits); `test_near_tie_is_recorded_not_failed` (tokens differ at one position where the oracle's first-minus-second margin is 0.3 and the logit difference is 0.5 → passed, `near_ties == 1`); `test_divergence_with_large_margin_fails` (margin 5.0, logit difference 0.5 → not passed, `exact_match_pct == 100 * 63 / 64`); `test_shorter_token_sequence_is_compared_on_its_length`. `test_quality.py`: `test_perplexity_of_zero_logits_is_vocabulary_size` (model_fn returns zeros; 5000-token input, vocabulary 1000 → 1000 within 1e-3); `test_perplexity_ignores_the_first_token_of_each_window`; `test_kl_of_equal_distributions_is_zero`; `test_kl_matches_manual_formula`; `test_lossy_gate_bounds` (ppl 1.9 x oracle passes, 2.0 x fails; kl 0.99 passes, 1.0 fails).
- [ ] **Step 3:** Run `uv run pytest tests/eval -q`; expected: FAIL, modules missing.
- [ ] **Step 4:** Implement C7. `build_oracle` loads the model with Hugging Face transformers in BF16 on the GPU, records the last-position prefill logits and 64 greedy tokens per prompt, and the WikiText-2 perplexity (test split, non-overlapping 2,048-token windows). It writes `oracle.pt` through a temporary file and rename. WikiText-2 comes from `datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")`, texts joined with `"\n\n"`.
- [ ] **Step 5:** Run `uv run pytest tests/eval -q`; expected: PASS.
- [ ] **Step 6:** Build the oracle: `uv run --group oracle python -m pocketserve.eval.correctness --build-oracle`; expected: `results/oracle/oracle.pt` exists and the command prints the perplexity.
- [ ] **Step 7:** `./check.sh` green. Integrator commits Task 3's files and `results/oracle/`.

### Task 4: Triton fusion kernels and per-operation micro-benchmark

**Files:** Create: `src/pocketserve/kernels/__init__.py`, `kernels/rmsnorm_triton.py`, `kernels/qknorm_rope_triton.py`, `kernels/swiglu_triton.py`, `benchmarks/microbench_ops.py`; Test: `tests/kernels/test_rmsnorm_triton.py`, `test_qknorm_rope_triton.py`, `test_swiglu_triton.py`

**Consumes:** C4 (first three entries), C3 shapes (`hidden_size` 2048, 16 and 8 heads, head_dim 128, intermediate 6144).

- [ ] **Step 1:** Failing tests (all gpu), each comparing the Triton wrapper with a short torch reference written in the test: `test_matches_reference` (random BF16 input, rows 1, 7, 512; max relative diff < 2e-2, since BF16); `test_large_values_do_not_overflow` (input scaled by 1e3); for `qknorm_rope`: `test_matches_reference_at_long_positions` (positions 0, 1, 4095, 8191) and `test_without_norm_weights` (`None` weights skip the norms).
- [ ] **Step 2:** Run `uv run pytest tests/kernels -q`; expected: FAIL.
- [ ] **Step 3:** Implement the three kernels. One program handles one token row (and one head for `qknorm_rope`); choose block sizes and warps by measurement on this GPU and record the choice in a module docstring.
- [ ] **Step 4:** Run the kernel tests; expected: PASS.
- [ ] **Step 5:** `benchmarks/microbench_ops.py`: for each of the three operations, at token counts 1 and 512, measure eager torch, the eager torch function under `torch.compile`, and the Triton wrapper (CUDA events, 20 warm-up, 200 iterations). Append lines `{"op", "impl", "num_tokens", "us_p50", "us_p99", "run_id", "timestamp"}` to `results/microbench.jsonl`. Run it under the GPU lock. Expected: 18 lines.
- [ ] **Step 6:** `./check.sh` green. Integrator commits Task 4's files and `results/microbench.jsonl`.

### Task 5: INT4 packing and kernel

**Files:** Create: `src/pocketserve/quant/__init__.py`, `quant/pack_int4.py`, `src/pocketserve/kernels/w4a16_gemv_triton.py`; Test: `tests/quant/test_pack_int4.py`, `tests/kernels/test_w4a16_gemv_triton.py`

**Consumes:** C4 (`int4_matmul`), C5.

- [ ] **Step 1:** Failing tests. `test_pack_int4.py`: `test_round_trip_is_within_half_step` (`unpack_int4(pack_int4(w))` within one quantisation step of `w` everywhere; `w` 64 x 256); `test_group_size_64_and_128_both_pack` (`packed.shape == (64, 32)`); `test_k_not_divisible_by_group_size_raises` (`ValueError` for k = 200, group 128); `test_awq_scale_reduces_error` ( activations with one dominant input channel: reconstruction error with the searched scale is not larger than without); `test_decode_formula` (a hand-set word decodes to known values). `test_w4a16_gemv_triton.py` (gpu): `test_matches_unpacked_matmul` (rows 1, 3, 17, 512; n = 256, k = 2048; max relative diff < 2e-2 against `x @ unpack_int4(w).T`); `test_matches_for_group_size_64`; `test_non_power_of_two_output_size` (n = 300).
- [ ] **Step 2:** Run `uv run pytest tests/quant tests/kernels/test_w4a16_gemv_triton.py -q`; expected: FAIL.
- [ ] **Step 3:** Implement C5 and the kernel: one word load per eight weights, unpack by shift and mask, multiply by BF16 activations, FP32 accumulation; split the reduction for one row, tile for several rows.
- [ ] **Step 4:** Run the tests; expected: PASS.
- [ ] **Step 5:** `./check.sh` green. Integrator commits Task 5's files.

### Task 6: Paged KV kernels and paged cache

**Files:** Create: `src/pocketserve/kernels/kv_cache_triton.py`, `kernels/paged_attn_triton.py`, `kernels/paged_prefill_attn_triton.py`, `src/pocketserve/model/paged_cache.py`; Test: `tests/kernels/test_kv_cache_triton.py`, `tests/kernels/test_paged_attn_triton.py`, `tests/model/test_paged_cache.py`

**Consumes:** C3 (`AttentionPlan`, the cache method signatures), C4 (`store_paged`, `paged_decode_attention`, `paged_prefill_attention`).

- [ ] **Step 1:** Failing tests (gpu), with a torch reference that gathers keys and values through the block table: `test_store_writes_each_token_to_its_slot`; `test_decode_matches_reference` (batch 5, lengths 1, 16, 17, 64, 300; two sequences share a block); `test_decode_with_zero_length_sequence_returns_zeros` (padding row); `test_prefill_chunk_matches_full_attention` (a sequence of 70 tokens stored in two chunks of 40 and 30 equals one full causal pass); `test_prefill_chunk_is_causal_inside_the_chunk`.
- [ ] **Step 2:** Run `uv run pytest tests/kernels/test_kv_cache_triton.py tests/kernels/test_paged_attn_triton.py -q`; expected: FAIL.
- [ ] **Step 3:** Implement the three wrappers. The decode kernel splits the key/value length across programs and reduces the partial results; the prefill kernel assigns each program one query block of one sequence.
- [ ] **Step 4:** `PagedKVCache` (C3) over these kernels. Failing test in `test_paged_cache.py` (gpu): `test_paged_cache_equals_static_cache` (random q, k, v; two sequences, block size 16, lengths 1 and 40, two store passes; max diff < 1e-3). Run; expected: PASS.
- [ ] **Step 5:** `./check.sh` green. Integrator commits Task 6's files.

### Task 7: Block manager

**Files:** Create: `src/pocketserve/serving/__init__.py`, `serving/block_manager.py`; Test: `tests/serving/test_block_manager.py`

**Consumes:** C6.

- [ ] **Step 1:** Failing tests: `test_allocate_rounds_up_to_whole_blocks` (block size 16, 33 tokens → 3 blocks); `test_append_crosses_block_boundary_once` (33 tokens, then 1); `test_free_returns_blocks_to_pool`; `test_out_of_blocks_raises` (pool of 4 blocks, request for 65 tokens); `test_truncate_releases_trailing_blocks` (40 → 16 tokens frees one block); `test_slot_mapping_is_contiguous_inside_a_block`; `test_prefix_hit_reuses_blocks` (cache on; second sequence with the same first 32 tokens shares the first two block numbers); `test_partial_block_is_never_shared` (17 shared tokens → first block shared, second not); `test_shared_block_survives_one_free` (two sequences share block 0; freeing the first leaves the second's table unchanged and the block unallocated); `test_eviction_reuses_least_recently_freed_block`; `test_wasted_pct` (33 live tokens in 3 blocks of 16 → wasted 31.25 %); `test_unknown_sequence_id_raises` (`KeyError`).
- [ ] **Step 2:** Run `uv run pytest tests/serving/test_block_manager.py -q`; expected: FAIL.
- [ ] **Step 3:** Implement C6. Block hash: `hashlib.blake2b(parent_hash + token block)`; reference counts per block; freed cached blocks wait in an ordered structure until a new allocation needs a block.
- [ ] **Step 4:** Run the tests; expected: PASS.
- [ ] **Step 5:** `./check.sh` green. Integrator commits Task 7's files.

### Task 8: Runtime, hardware roofline, workloads

**Files:** Create: `src/pocketserve/runtime.py`, `benchmarks/hardware_roofline.py`, `benchmarks/workloads.py`; Test: `tests/test_runtime.py`, `tests/benchmarks/test_workloads.py`

**Consumes:** C1b.

- [ ] **Step 1:** Failing tests. `test_runtime.py`: `test_result_line_omits_empty_fields`; `test_write_result_appends_to_track_file` (A goes to `track_a.jsonl`, B to `track_b.jsonl`); `test_gpu_lock_is_exclusive` (a second `gpu_lock()` in a subprocess waits for the first; use `multiprocessing` with a 1-second hold); `test_sample_gpu_reads_clock_power_temperature`. `test_workloads.py`: `test_track_a_prompt_has_requested_length` (128, 1024, 4096); `test_workloads_are_reproducible` (two calls with the same seed give equal token lists); `test_variable_mix_lengths_are_within_bounds` (32 requests; prompts 64 to 1024; outputs 32 to 512); `test_shared_prefix_mix_shares_prefix` (32 requests; first 1500 tokens identical; token 1500 differs between requests); `test_interruption_arrives_at_step_80`.
- [ ] **Step 2:** Run `uv run pytest tests/test_runtime.py tests/benchmarks -q`; expected: FAIL.
- [ ] **Step 3:** Implement C8. `StepTimer.measure` runs the host function, records its time, then the GPU function between two CUDA events. `throttled` is true when the clock fell by more than 10 % during a run.
- [ ] **Step 4:** Implement workloads. Serving workloads: spans of real text from ShareGPT (`anon8231489123/ShareGPT_Vicuna_unfiltered`), downloaded into `data/` at the revision pinned as `SHAREGPT_REVISION` in the code, drawn by a seeded `random.Random`. Track A: prefixes of the committed `benchmarks/prompts/track_a_prompts.json` (token-ID spans of 128, 1,024, 4,096 and 8,192 tokens). If the repository cannot be downloaded, stop and report; do not substitute other text.
- [ ] **Step 5:** Run the tests; expected: PASS.
- [ ] **Step 6:** Run `uv run python benchmarks/hardware_roofline.py` under the lock; expected: `results/hardware.json` with copy bandwidth, BF16 TFLOP/s, the `torch._scaled_mm` result on this GPU, the SDPA backends that run and the default kernel's name.
- [ ] **Step 7:** `./check.sh` green. Integrator commits Task 8's files and `results/hardware.json`.

### Task 9: Tables and figures

**Files:** Create: `viz/__init__.py`, `viz/generate_blog_assets.py`; Test: `tests/viz/test_generate_blog_assets.py`

**Consumes:** C8 (result line keys), `results/microbench.jsonl` keys (Task 4).

- [ ] **Step 1:** Failing test: `test_every_figure_and_table_is_written` (a synthetic `results/` built in the test with one line per stage; the script writes the 10 figures of spec 12.1 as SVG and PNG into `results/figures/` and `track_a.md`, `track_b.md`, `what_failed.md` into `results/tables/`; a figure whose source lines are missing is skipped and listed in the printed summary).
- [ ] **Step 2:** Run `uv run pytest tests/viz -q`; expected: FAIL.
- [ ] **Step 3:** Implement. One function per figure and per table; one colour palette in one place; each chart states the GPU name in its title. Command: `uv run python viz/generate_blog_assets.py`.
- [ ] **Step 4:** Run the test; expected: PASS.
- [ ] **Step 5:** `./check.sh` green. Integrator commits Task 9's files.

### Wave 1 review

- [ ] A fresh reviewer reads every file of Tasks 2 to 9 against the code standard and the spec, and reports defects by file and line. The integrator fixes them and commits before Wave 2 starts.

## Wave 2: one engine (Tasks 10 and 11 run in parallel; Task 12 starts when both are committed)

### Task 10: Model integration (fusions, INT4, compile, paged path)

**Files:** Modify: `src/pocketserve/model/qwen3.py`, `model/layers.py`; Test: `tests/model/test_model_options.py`

**Consumes:** C3 (including Task 6's `PagedKVCache`), C4, C5.

- [ ] **Step 1:** Failing tests (gpu). `test_model_options.py`: `test_paged_decode_equals_static_cache` (64 tokens on 3 oracle prompts; equal tokens); `test_mixed_prefill_and_decode_matches_separate_steps` (sequence A decodes while sequence B prefills 300 tokens in two chunks of 150 in the same passes; final logits equal those from running each alone); `test_each_fusion_preserves_tokens` (64 tokens on 2 oracle prompts per fusion and for all three); `test_int4_triton_preserves_argmax_for_most_positions` (at least 95 % of the 8 x 8 prefill argmaxes equal BF16's); `test_int4_naive_equals_int4_triton_logits` (max diff < 0.5); `test_compile_preserves_tokens` (32 tokens on 2 prompts); `test_bytes_per_decode_token_drops_with_int4` (INT4 total is less than 45 % of BF16).
- [ ] **Step 2:** Run `uv run pytest tests/model -q`; expected: FAIL on the new files.
- [ ] **Step 3:** Add the paged path to `Qwen3Model.forward` (a `PagedKVCache` with `AttentionPlan.block_tables` and `slot_mapping`), fusion switches, `Linear` variants for `int4_naive` and `int4_triton`, and `ModelOptions` handling.
- [ ] **Step 4:** Run `uv run pytest tests/model -q`; expected: PASS.
- [ ] **Step 5:** `./check.sh` green. Integrator commits Task 10's files.

### Task 11: Engine, schedulers, CUDA Graphs (B8 to B11a)

**Files:** Create: `src/pocketserve/serving/sampling.py`, `serving/request.py`, `serving/scheduler.py`, `serving/cuda_graph.py`, `serving/engine.py`; Test: `tests/serving/test_sampling.py`, `test_scheduler.py`, `test_cuda_graph.py`, `test_engine.py`

**Consumes:** C1, C3, C6, C9.

- [ ] **Step 1:** Failing tests. `test_sampling.py` (gpu): `test_temperature_zero_is_greedy`; `test_top_k_zero_keeps_all_tokens`; `test_top_p_keeps_smallest_prefix_above_p`; `test_same_seed_repeats`. `test_scheduler.py` (no GPU; a scheduler constructor takes the block manager, the configuration and a callable that reports free blocks): `test_static_forms_batches_in_arrival_order` (10 requests, batch 4 → 4, 4, 2); `test_static_keeps_finished_slots_until_batch_ends`; `test_continuous_admits_when_blocks_allow`; `test_continuous_preempts_newest_when_out_of_blocks` (the pre-empted request returns to waiting with no blocks); `test_prompt_longer_than_max_seq_len_raises` (`ValueError`); `test_empty_prompt_raises` (`ValueError`); `test_prefix_cache_toggle_changes_block_reuse`. `test_cuda_graph.py` (gpu): `test_padded_batch_matches_eager` (3 live rows in the bucket of 4; logits equal eager logits, no NaN); `test_every_bucket_size_is_captured`. `test_engine.py` (gpu; small model built from random weights with `ModelConfig(num_layers=2, hidden_size=64, ...)` so tests run in seconds): `test_generate_matches_single_sequence_runs` (3 prompts in one run equal 3 separate runs, greedy); `test_stops_at_end_of_sequence` (`finish_reason == "stop"`, the end token is the last output token); `test_stops_at_max_new_tokens`; `test_generation_is_cut_at_max_seq_len` (prompt 4000, `max_new_tokens=256`, `max_seq_len=4096` → 96 tokens, `finish_reason == "length"`); `test_wasted_pct_static_vs_paged` (prompts of 64 and 512 tokens, batch 8: static wasted % is larger than paged's); `test_ttft_and_itl_are_positive_and_ordered` (0 < TTFT, every inter-token latency > 0).
- [ ] **Step 2:** Run `uv run pytest tests/serving -q`; expected: FAIL.
- [ ] **Step 3:** Implement C9. Static batching pads prompts to the batch's longest and keeps every row until the last request of the batch finishes. Continuous batching admits after every step and pre-empts the most recently admitted request. The decode step runs through `DecodeGraphRunner` when `cuda_graph` is on; passes with prefill tokens never do.
- [ ] **Step 4:** Run `uv run pytest tests/serving -q`; expected: PASS.
- [ ] **Step 5:** `./check.sh` green. Integrator commits Task 11's files.

### Task 12: Benchmark runner

**Files:** Create: `benchmarks/run_ablation.py`, `benchmarks/stages.py`, `benchmarks/profile_step.py`; Modify: `src/pocketserve/serving/speculative.py` is not touched here (Task 14); Test: `tests/benchmarks/test_stages.py`

**Consumes:** C1, C7, C8, C9.

- [ ] **Step 1:** Failing test: `test_every_stage_has_a_runner` (each of the 21 stage IDs maps to a workload kind and a gate kind; the quantisation stages map to the lossy gate).
- [ ] **Step 2:** Run `uv run pytest tests/benchmarks/test_stages.py -q`; expected: FAIL.
- [ ] **Step 3:** Implement. Command: `uv run python benchmarks/run_ablation.py --stage <ID> [--set flag=value ...] [--repeat 3]`. Track A runs prompt lengths 128, 1024 and 4096 (8192 for A7), 256 generated tokens; it reports TTFT as prefill time and tokens per second from the decode steps. Track B runs the workload of its stage (B8 to B11a: variable-length mix; B11a also the shared-prefix mix cold, 50 % and 90 % cached, by running one warm-up request first). Lossless stages run the 8 oracle prompts as the gate; lossy stages run perplexity and KL. MBU uses `bytes_per_decode_token` and the measured bandwidth. The `--set` values are recorded in `variant`. Every stage ID is registered here, including A6c, A7, A12 and B11b, whose engine parts arrive in Wave 3. B11b and B11a both run the interruption workload, which gives the with-and-without comparison.
- [ ] **Step 4:** `profile_step.py --stage A1 --out results/traces/A1.json` writes a Chrome trace and a per-kernel table for one decode step.
- [ ] **Step 5:** Run under the lock: `--stage A0`, `A1`, `A2`, `A4`, `A6`, `B8`, `B9`, `B10`; expected: one line per run in `results/`, each with `passed_gate == true`.
- [ ] **Step 6:** `./check.sh` green. Integrator commits Task 12's files and `results/`.

## Wave 3: remaining stages (Tasks 13 to 16 run in parallel; no two of them edit the same file)

### Task 13: Chunked prefill (B11b)

**Files:** Modify: `src/pocketserve/serving/scheduler.py`, `serving/engine.py`; Test: `tests/serving/test_scheduler.py` (add), `tests/serving/test_chunked_prefill.py`

- [ ] **Step 1:** Failing tests: `test_long_prompt_is_split_into_chunks_of_at_most_the_budget` (prompt 1300, budget 512 → 3 passes with 512, 512, 276 prefill tokens); `test_decode_tokens_share_the_pass_with_a_prefill_chunk` (a decoding sequence appears in every pass of another sequence's prefill); `test_chunked_prefill_changes_no_tokens` (greedy output of a 1500-token prompt with and without chunked prefill).
- [ ] **Step 2:** Run `uv run pytest tests/serving/test_chunked_prefill.py -q`; expected: FAIL.
- [ ] **Step 3:** Implement. The token budget counts prefill and decode tokens together; decode tokens are never deferred.
- [ ] **Step 4:** Run the tests; expected: PASS. Then `uv run python benchmarks/run_ablation.py --stage B11b`; expected: a line with `passed_gate == true` and `itl_timeline_ms` present.
- [ ] **Step 5:** `./check.sh` green. Integrator commits Task 13's files.

### Task 14: Speculative decoding (A12)

**Files:** Create: `src/pocketserve/serving/speculative.py`; Test: `tests/serving/test_speculative.py`

**Consumes:** C3, C6, C9, C10.

- [ ] **Step 1:** Failing tests (gpu). `test_greedy_speculation_equals_target_only_decoding` (64 tokens on 3 oracle prompts); `test_rejection_probability_is_min_one_p_over_q` (seeded; 20,000 draws from fixed two-token distributions; the acceptance frequency is within 1 % of the expected value); `test_resampled_token_never_equals_rejected_token`; `test_rejected_tokens_release_blocks` (block table length equals the accepted length); `test_acceptance_rate_is_reported`.
- [ ] **Step 2:** Run `uv run pytest tests/serving/test_speculative.py -q`; expected: FAIL.
- [ ] **Step 3:** Implement C10: K draft steps, one target pass over K + 1 positions, acceptance rule from the spec, rollback through `BlockManager.truncate`.
- [ ] **Step 4:** Run the tests; expected: PASS.
- [ ] **Step 5:** `./check.sh` green. Integrator commits Task 14's files.

### Task 15: 8-bit KV cache (A7)

**Files:** Modify: `src/pocketserve/kernels/kv_cache_triton.py`, `src/pocketserve/model/paged_cache.py`; Test: `tests/kernels/test_kv_cache_triton.py` (add), `tests/model/test_kv_dtype.py`

- [ ] **Step 1:** Failing tests (gpu): `test_fp8_round_trip_relative_error` (max relative error < 0.1 on values of magnitude 1 to 30); `test_int8_per_head_round_trip_relative_error` (max relative error < 0.02); `test_quantised_cache_tokens_match_bf16_for_most_positions` (at least 95 % of 8 x 8 prefill argmaxes); `test_pool_bytes_halve`.
- [ ] **Step 2:** Run `uv run pytest tests/model/test_kv_dtype.py -q`; expected: FAIL.
- [ ] **Step 3:** Implement storage scaling per head in the store kernel and the scale-back in both attention kernels.
- [ ] **Step 4:** Run the tests; expected: PASS.
- [ ] **Step 5:** `./check.sh` green. Integrator commits Task 15's files.

### Task 16: FP8 linear layers (A6c)

**Files:** Create: `src/pocketserve/quant/fp8_linear.py`; Modify: `src/pocketserve/model/layers.py`, `model/qwen3.py`; Test: `tests/quant/test_fp8_linear.py`

- [ ] **Step 1:** Failing tests (gpu): `test_fp8_linear_matches_bf16` (max relative error < 0.1 on activations of magnitude 1 to 30); `test_fp8_preserves_argmax_for_most_positions` (at least 95 % of 8 x 8 prefill argmaxes).
- [ ] **Step 2:** Run `uv run pytest tests/quant/test_fp8_linear.py -q`; expected: FAIL.
- [ ] **Step 3:** Implement through `torch._scaled_mm` as probed in Task 8. If `hardware.json` says `scaled_mm_supported` is false, the linear's constructor raises `NotImplementedError("torch._scaled_mm is not supported on this GPU")`, the runner skips A6c, and `what_failed.md` states the reason from `hardware.json`.
- [ ] **Step 4:** Run the tests; expected: PASS.
- [ ] **Step 5:** `./check.sh` green. Integrator commits Task 16's files.

### Wave 3 review

- [ ] The reviewer reads the Wave 2 and Wave 3 changes as for Wave 1. The integrator fixes and commits.

## Wave 4: measurements, comparison, documents

### Task 17: External reference runs

**Files:** Create: `benchmarks/compare_external.py`, `benchmarks/external_vllm.py`; Test: `tests/benchmarks/test_compare_external.py` (result conversion only). Owner's decision: official vLLM is the only external reference; llama.cpp is out of scope.

- [ ] **Step 1:** Create `envs/vllm` with `uv venv` and install the newest vLLM that supports Python 3.13; record its version.
- [ ] **Step 2:** `external_vllm.py` runs the same prompt files through vLLM offline inference and prints one JSON line per request with first-token time and per-token times. Its memory fraction is set so that its pool plus the 956 MiB desktop use stays below the total; the value goes into the result line.
- [ ] **Step 4:** `compare_external.py --engine vllm --stage A6|A12|BMAX` converts the output to `ResultLine` rows with stage ID `REF-vllm`.
- [ ] **Step 5:** `./check.sh` green. Integrator commits.

### Task 18: Final measurement run

- [ ] **Step 1:** `uv run python benchmarks/run_ablation.py --all` runs every stage and its variants: A5A to A5C and A6n, A6 on both the eager and the compiled base; A6 with group sizes 64 and 128 and both methods; A7 at 4096 and 8192; A12 with K in {2, 3, 4, 5, 6, 8} in the three domains, greedy and at temperature 1.0; B8 at batch sizes 4, 8, 16; B8 to B11b at concurrency 1, 4, 8, 16, 32, 64; the largest concurrent request count for B8 and BMAX.
- [ ] **Step 2:** `profile_step.py` for A1 and A4.
- [ ] **Step 3:** The batch-invariance check: largest logit difference for one prompt decoded alone and inside a batch of 8; written to `results/batch_invariance.json`.
- [ ] **Step 4:** Integrator commits `results/`.

### Task 19: Tables, figures, README

**Files:** Create: `README.md`; Modify: `viz/generate_blog_assets.py` as the real result lines require

- [ ] **Step 1:** `uv run python viz/generate_blog_assets.py`; expected: 10 figures as SVG and PNG and 3 tables, none skipped.
- [ ] **Step 2:** README: what the engine is, the stage table with measured numbers, the main chart, repository layout, and the reproduction commands (`uv sync --all-groups`, `./check.sh`, `uv run python benchmarks/run_ablation.py --all`).
- [ ] **Step 3:** Final review of the whole repository by the reviewer; fixes committed.
- [ ] **Step 4:** Integrator commits.

## Review Focus

Five conditions the spec implies but no task above exercises on its own, each pinned by the test named:

1. A request whose prompt plus generation would pass `max_seq_len` must finish with reason `"length"` at the limit, not crash or wrap: `test_generation_is_cut_at_max_seq_len` (Task 11).
2. A decode batch smaller than its CUDA-graph bucket has padded rows; live rows must equal eager results with no NaN: `test_padded_batch_matches_eager` (Task 11).
3. A weight matrix whose reduction length is not a multiple of the group size must be rejected when packed: `test_k_not_divisible_by_group_size_raises` (Task 5).
4. A prefix-cached block still used by a second sequence must not be handed out when the first frees it: `test_shared_block_survives_one_free` (Task 7).
5. A prompt with no tokens, or longer than `max_seq_len`, must be refused when submitted: `test_empty_prompt_raises`, `test_prompt_longer_than_max_seq_len_raises` (Task 11).
