"""Scheduling and block ownership across request lifetimes."""

import pytest

from pocketserve.config import EngineConfig
from pocketserve.serving.block_manager import BlockManager
from pocketserve.serving.request import Request, RequestState
from pocketserve.serving.sampling import SamplingParams
from pocketserve.serving.scheduler import Scheduler


def _requests(n: int) -> list[Request]:
    return [Request(i, [i + 1], SamplingParams()) for i in range(n)]


def test_static_forms_batches_in_arrival_order() -> None:
    scheduler = Scheduler(None, EngineConfig(scheduler="static", max_batch_size=4))
    for request in _requests(10):
        scheduler.add(request)
    batches = []
    for _ in range(3):
        batch = scheduler.schedule(0)
        batches.append([r.request_id for r in batch])
        for r in batch:
            scheduler.finish(r)
    assert batches == [list(range(4)), list(range(4, 8)), [8, 9]]


def test_static_keeps_finished_slots_until_batch_ends() -> None:
    scheduler = Scheduler(None, EngineConfig(scheduler="static", max_batch_size=2))
    for request in _requests(3):
        scheduler.add(request)
    first = scheduler.schedule(0)
    scheduler.finish(first[0])
    assert [r.request_id for r in scheduler.schedule(1)] == [1]
    scheduler.finish(first[1])
    assert [r.request_id for r in scheduler.schedule(2)] == [2]


def test_continuous_admits_when_blocks_allow() -> None:
    blocks = BlockManager(4, 2)
    scheduler = Scheduler(
        blocks,
        EngineConfig(
            kv_cache="paged",
            attn_backend="triton",
            scheduler="continuous",
            block_size=2,
            max_batch_size=2,
        ),
    )
    for request in _requests(3):
        scheduler.add(request)
    first = scheduler.schedule(0)
    assert [r.request_id for r in first] == [0]
    assert [r.request_id for r in scheduler.schedule(1)] == [0, 1]
    scheduler.finish(first[0])
    assert [r.request_id for r in scheduler.schedule(2)] == [1, 2]


def test_continuous_admits_one_prefill_per_step_with_decoders() -> None:
    blocks = BlockManager(20, 2)
    config = EngineConfig(
        kv_cache="paged",
        attn_backend="triton",
        scheduler="continuous",
        block_size=2,
        max_batch_size=4,
    )
    scheduler = Scheduler(blocks, config)
    requests = _requests(4)
    scheduler.add(requests[0])
    scheduler.add(requests[1])
    assert [r.request_id for r in scheduler.schedule(0)] == [0]
    requests[0].computed_tokens = 1
    requests[0].output_ids.append(10)
    assert [r.request_id for r in scheduler.schedule(1)] == [0, 1]
    requests[0].computed_tokens = 2
    requests[0].output_ids.append(11)
    requests[1].computed_tokens = 1
    requests[1].output_ids.append(12)
    scheduler.add(requests[2])
    scheduler.add(requests[3])
    assert [r.request_id for r in scheduler.schedule(2)] == [0, 1, 2]
    assert requests[3].state == RequestState.WAITING
    requests[2].computed_tokens = 1
    requests[2].output_ids.append(13)
    assert [r.request_id for r in scheduler.schedule(3)] == [0, 1, 2, 3]


def test_continuous_preempts_newest_when_out_of_blocks() -> None:
    blocks = BlockManager(2, 1)
    scheduler = Scheduler(
        blocks,
        EngineConfig(
            kv_cache="paged",
            attn_backend="triton",
            scheduler="continuous",
            block_size=1,
            max_batch_size=2,
        ),
    )
    requests = _requests(2)
    for request in requests:
        scheduler.add(request)
    scheduler.schedule(0)
    requests[0].computed_tokens = 1
    assert [r.request_id for r in scheduler.schedule(1)] == [0, 1]
    requests[0].output_ids.append(8)
    assert [r.request_id for r in scheduler.schedule(2)] == [0]
    assert requests[1].state == RequestState.WAITING
    with pytest.raises(KeyError):
        blocks.block_table(1)


def test_empty_prompt_raises() -> None:
    scheduler = Scheduler(None, EngineConfig(max_seq_len=2))
    with pytest.raises(ValueError):
        scheduler.add(Request(0, [], SamplingParams()))


def test_prompt_longer_than_max_seq_len_raises() -> None:
    scheduler = Scheduler(None, EngineConfig(max_seq_len=2))
    with pytest.raises(ValueError):
        scheduler.add(Request(0, [1, 2, 3], SamplingParams()))


def test_prefix_cache_toggle_changes_block_reuse() -> None:
    for enabled in (False, True):
        manager = BlockManager(4, 2, prefix_cache=enabled)
        config = EngineConfig(
            kv_cache="paged",
            attn_backend="triton",
            scheduler="continuous",
            block_size=2,
            max_batch_size=1,
            prefix_cache=enabled,
        )
        scheduler = Scheduler(manager, config)
        first = Request(0, [1, 2, 3], SamplingParams())
        scheduler.add(first)
        scheduler.schedule(0)
        manager.mark_computed(0, 3)
        scheduler.finish(first)
        second = Request(1, [1, 2, 4], SamplingParams())
        scheduler.add(second)
        scheduler.schedule(1)
        assert second.computed_tokens == (2 if enabled else 0)
