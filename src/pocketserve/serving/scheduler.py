"""Arrival-ordered static and iteration-level continuous scheduling."""

from collections.abc import Callable

from pocketserve.config import EngineConfig
from pocketserve.serving.block_manager import BlockManager, OutOfBlocksError
from pocketserve.serving.request import Request, RequestState


class Scheduler:
    """Schedule requests and paged blocks.

    Without chunked prefill, continuous scheduling admits at most one waiting
    prefill per step, alongside the running requests' decode tokens.
    """

    def __init__(
        self,
        blocks: BlockManager | None,
        config: EngineConfig,
        free_blocks: Callable[[], int] | None = None,
    ) -> None:
        self.blocks = blocks
        self.config = config
        self.free_blocks = free_blocks
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self._batch: list[Request] = []
        self._reserved_blocks = 0
        self._batch_capacity = 0

    def add(self, request: Request) -> None:
        """Enqueue a valid request in arrival order."""
        if not request.prompt_ids:
            raise ValueError("prompt must not be empty")
        if len(request.prompt_ids) > self.config.max_seq_len:
            raise ValueError("prompt exceeds max_seq_len")
        if request.arrival_step < 0:
            raise ValueError("arrival_step must be nonnegative")
        self.waiting.append(request)
        self.waiting.sort(key=lambda r: (r.arrival_step, r.request_id))

    def _preempt(self, request: Request) -> None:
        assert self.blocks is not None
        self.blocks.free(request.request_id)
        self.running.remove(request)
        request.state = RequestState.WAITING
        request.computed_tokens = request.allocated_tokens = 0
        request.cache_row = -1
        self.waiting.insert(0, request)

    def schedule(self, step: int) -> list[Request]:
        """Prepare the next running set, preempting the newest on KV pressure."""
        continuous = self.config.scheduler == "continuous"
        if self._batch and not continuous:
            if any(r.state != RequestState.FINISHED for r in self._batch):
                if self.blocks is not None:
                    for request in self.running:
                        tokens = request.prompt_ids + request.output_ids
                        self.blocks.append_tokens(
                            request.request_id, tokens[request.allocated_tokens :]
                        )
                        request.allocated_tokens = len(tokens)
                return [r for r in self._batch if r.state == RequestState.RUNNING]
            for r in self._batch:
                if self.blocks is not None:
                    self.blocks.free(r.request_id)
            self._batch.clear()
            self._reserved_blocks = 0
        if not continuous and not self._batch and self.blocks is not None:
            self._batch_capacity = self.blocks.num_free_blocks
        if continuous and self.blocks is not None:
            # Preemption only removes requests from the tail, never earlier rows.
            index = 0
            while index < len(self.running):
                request = self.running[index]
                # Admission already allocated the whole prompt and any preempted output.
                prompt_len = len(request.prompt_ids)
                pending = request.output_ids[request.allocated_tokens - prompt_len :]
                while pending:
                    try:
                        self.blocks.append_tokens(request.request_id, pending)
                        request.allocated_tokens += len(pending)
                        break
                    except OutOfBlocksError:
                        victim = self.running[-1]
                        self._preempt(victim)
                        if victim is request:
                            break
                index += 1
        limit = 1 if self.config.scheduler == "single" else self.config.max_batch_size
        if self.config.chunked_prefill:
            limit = min(limit, self.config.max_num_batched_tokens)
        used_rows = {r.cache_row for r in self.running}
        while self.waiting and len(self.running) < limit:
            request = self.waiting[0]
            if request.arrival_step > step:
                break
            tokens = request.prompt_ids + request.output_ids
            reservation = 0
            if self.blocks is not None and not continuous:
                final_length = min(
                    self.config.max_seq_len,
                    len(request.prompt_ids) + request.params.max_new_tokens - 1,
                )
                reservation = (final_length + self.config.block_size - 1) // self.config.block_size
                if self._reserved_blocks + reservation > self._batch_capacity:
                    if not self.running:
                        raise ValueError("request exceeds available KV block capacity")
                    break
            if self.blocks is not None:
                try:
                    self.blocks.allocate(request.request_id, tokens)
                    reusable = self.blocks.computed_prefix(request.request_id)
                    # The final token must be evaluated to produce logits.
                    request.computed_tokens = min(reusable, len(tokens) - 1)
                except OutOfBlocksError:
                    if not self.running and not self.blocks.can_allocate(len(tokens)):
                        raise ValueError("request exceeds available KV block capacity") from None
                    break
            self.waiting.pop(0)
            request.allocated_tokens = len(tokens)
            request.cache_row = next(i for i in range(limit) if i not in used_rows)
            used_rows.add(request.cache_row)
            request.state = RequestState.RUNNING
            self.running.append(request)
            if not continuous:
                self._batch.append(request)
                self._reserved_blocks += reservation
            elif not self.config.chunked_prefill:
                break
        return self.running.copy()

    @property
    def reserved_batch(self) -> list[Request]:
        """Return the current static batch, including finished rows."""
        return self._batch.copy()

    def release_batch(self) -> None:
        """Release the final static batch after all of its requests finish."""
        if self.blocks is not None:
            for request in self._batch:
                self.blocks.free(request.request_id)
        self._batch.clear()
        self._reserved_blocks = 0

    def finish(self, request: Request) -> None:
        """Finish a request, releasing continuous-batch blocks immediately."""
        request.state = RequestState.FINISHED
        self.running.remove(request)
        if self.config.scheduler == "continuous" and self.blocks is not None:
            self.blocks.free(request.request_id)
