"""Exercise paged block allocation, sharing, and cache eviction."""

import pytest

import pocketserve.serving.block_manager as block_manager
from pocketserve.serving.block_manager import BlockManager, OutOfBlocksError


def test_live_tokens_count_computed_physical_slots_only() -> None:
    """Uncomputed prompts and inactive retained blocks are not live KV."""
    manager = BlockManager(6, 2, prefix_cache=True)
    manager.allocate(1, [1, 2, 3, 4, 5])
    assert manager.live_tokens() == 0
    manager.mark_computed(1, 2)
    assert manager.live_tokens() == 2
    manager.allocate(2, [1, 2, 7, 8])
    assert manager.live_tokens() == 2
    manager.mark_computed(2, 3)
    assert manager.live_tokens() == 3
    assert manager.live_tokens([2]) == 3
    assert manager.live_tokens([1]) == 2


def test_computed_prefix_only_counts_contiguous_reused_computed_blocks() -> None:
    manager = BlockManager(400, 16, prefix_cache=True)
    shared = list(range(1500))
    manager.allocate(1, [*shared, 3000])
    assert manager.computed_prefix(1) == 0
    manager.allocate(2, [*shared, 3001])
    assert manager.computed_prefix(2) == 0
    manager.mark_computed(1, len(shared) + 1)
    manager.allocate(3, [*shared, 3002])
    assert manager.computed_prefix(3) == 1488
    manager.free(3)
    manager.allocate(3, [*shared, 3003])
    assert manager.computed_prefix(3) == 1488


def test_reused_blocks_are_masked_even_after_a_prefix_miss() -> None:
    manager = BlockManager(4, 2, prefix_cache=True)
    original = manager.allocate(1, [1, 2, 3, 4])
    manager.mark_computed(1, 4)
    manager.free(1)
    manager.allocate(2, [9, 10, 11, 12, 13, 14])
    manager.free(2)
    table = manager.allocate(3, [1, 2, 3, 4])
    assert table[1] == original[1]
    assert manager.computed_prefix(3) == 0
    assert manager.writable_slot_mapping(3, 0, 4) == [table[0] * 2, table[0] * 2 + 1, -1, -1]


def test_computed_prefix_is_zero_when_cache_disabled() -> None:
    manager = BlockManager(4, 4)
    manager.allocate(1, [1, 2, 3, 4])
    manager.mark_computed(1, 4)
    manager.allocate(2, [1, 2, 3, 4])
    assert manager.computed_prefix(2) == 0


def test_computed_prefix_stays_fixed_after_empty_allocation() -> None:
    manager = BlockManager(3, 2, prefix_cache=True)
    manager.allocate(1, [1, 2])
    manager.mark_computed(1, 2)
    manager.allocate(2, [])
    assert manager.computed_prefix(2) == 0
    manager.append_tokens(2, [1, 2])
    assert manager.computed_prefix(2) == 0


def test_allocate_rounds_up_to_whole_blocks() -> None:
    manager = BlockManager(4, 16)
    table = manager.allocate(1, list(range(33)))
    assert len(table) == 3
    assert len(set(table)) == 3
    assert manager.num_free_blocks == 1


def test_append_crosses_block_boundary_once() -> None:
    manager = BlockManager(4, 16)
    table = manager.allocate(1, list(range(33)))
    assert manager.append_tokens(1, [33]) == table
    assert manager.append_tokens(1, list(range(34, 49)))[:3] == table
    assert len(manager.block_table(1)) == 4


def test_free_returns_blocks_to_pool() -> None:
    manager = BlockManager(3, 16)
    manager.allocate(1, list(range(33)))
    manager.free(1)
    assert manager.num_free_blocks == 3
    assert manager.can_allocate(48)


def test_out_of_blocks_raises() -> None:
    manager = BlockManager(4, 16)
    with pytest.raises(OutOfBlocksError):
        manager.allocate(1, list(range(65)))
    assert manager.num_free_blocks == 4
    with pytest.raises(KeyError):
        manager.block_table(1)


def test_truncate_releases_trailing_blocks() -> None:
    manager = BlockManager(4, 16)
    table = manager.allocate(1, list(range(40)))
    manager.mark_computed(1, 40)
    assert manager.truncate(1, 16) == table[:1]
    assert manager.num_free_blocks == 3
    assert manager.live_tokens() == 16


def test_slot_mapping_is_contiguous_inside_a_block() -> None:
    manager = BlockManager(3, 4)
    first, second = manager.allocate(1, list(range(7)))
    assert manager.slot_mapping(1, 2, 4) == [
        first * 4 + 2,
        first * 4 + 3,
        second * 4,
        second * 4 + 1,
    ]


def test_prefix_hit_reuses_blocks() -> None:
    manager = BlockManager(6, 16, prefix_cache=True)
    first = manager.allocate(1, list(range(33)))
    manager.mark_computed(1, 33)
    second = manager.allocate(2, [*range(32), 99])
    assert second[:2] == first[:2]
    assert second[2] != first[2]
    stats = manager.cache_stats()
    assert stats.queried_blocks == 4
    assert stats.hit_blocks == 2


def test_partial_block_is_never_shared() -> None:
    manager = BlockManager(4, 16, prefix_cache=True)
    first = manager.allocate(1, list(range(17)))
    manager.mark_computed(1, 17)
    second = manager.allocate(2, list(range(17)))
    assert first[0] == second[0]
    assert first[1] != second[1]


def test_shared_block_survives_one_free() -> None:
    manager = BlockManager(2, 16, prefix_cache=True)
    first = manager.allocate(1, list(range(16)))
    manager.mark_computed(1, 16)
    second = manager.allocate(2, list(range(16)))
    manager.free(1)
    assert manager.block_table(2) == second == first
    other = manager.allocate(3, [42])
    assert other[0] != second[0]
    with pytest.raises(OutOfBlocksError):
        manager.allocate(4, [43])


def test_eviction_reuses_least_recently_freed_block() -> None:
    manager = BlockManager(3, 2, prefix_cache=True)
    first = manager.allocate(1, [1, 2])[0]
    second = manager.allocate(2, [3, 4])[0]
    manager.mark_computed(1, 2)
    manager.mark_computed(2, 2)
    manager.free(1)
    manager.free(2)
    assert manager.allocate(3, [5])[0] not in (first, second)
    assert manager.allocate(4, [6])[0] == first
    assert manager.allocate(5, [7])[0] == second


def test_wasted_pct() -> None:
    manager = BlockManager(3, 16)
    manager.allocate(1, list(range(33)))
    manager.mark_computed(1, 33)
    assert manager.allocated_slots() == 48
    assert manager.live_tokens() == 33
    assert (
        manager.allocated_slots() - manager.live_tokens()
    ) / manager.allocated_slots() * 100 == 31.25


def test_unknown_sequence_id_raises() -> None:
    manager = BlockManager(2, 16)
    with pytest.raises(KeyError):
        manager.block_table(1)
    with pytest.raises(KeyError):
        manager.append_tokens(1, [1])
    with pytest.raises(KeyError):
        manager.truncate(1, 0)
    with pytest.raises(KeyError):
        manager.free(1)
    with pytest.raises(KeyError):
        manager.slot_mapping(1, 0, 1)


def test_append_out_of_blocks_preserves_existing_sequence() -> None:
    manager = BlockManager(2, 4)
    table = manager.allocate(1, [1, 2, 3])
    manager.mark_computed(1, 3)
    with pytest.raises(OutOfBlocksError):
        manager.append_tokens(1, list(range(6)))
    assert manager.block_table(1) == table
    assert manager.live_tokens() == 3
    assert manager.num_free_blocks == 1


def test_cached_block_has_parent_specific_identity() -> None:
    manager = BlockManager(4, 2, prefix_cache=True)
    first = manager.allocate(1, [1, 2, 9, 9])
    second = manager.allocate(2, [3, 4, 9, 9])
    assert first[1] != second[1]


def test_freed_cached_blocks_are_reused_before_eviction() -> None:
    manager = BlockManager(1, 2, prefix_cache=True)
    original = manager.allocate(1, [1, 2])
    manager.mark_computed(1, 2)
    manager.free(1)
    assert manager.can_allocate(2)
    assert manager.allocate(2, [1, 2]) == original
    assert manager.cache_stats().hit_blocks == 1


def test_shared_slots_are_counted_once() -> None:
    manager = BlockManager(3, 4, prefix_cache=True)
    manager.allocate(1, [1, 2, 3, 4, 5])
    manager.mark_computed(1, 5)
    manager.allocate(2, [1, 2, 3, 4, 6])
    manager.mark_computed(2, 5)
    assert manager.allocated_slots() == 12
    assert manager.live_tokens() == 6


def test_slot_and_truncate_bounds_are_checked() -> None:
    manager = BlockManager(2, 4)
    manager.allocate(1, [1, 2, 3])
    for start, count in [(-1, 1), (0, -1), (2, 2)]:
        with pytest.raises(ValueError):
            manager.slot_mapping(1, start, count)
    for length in [-1, 4]:
        with pytest.raises(ValueError):
            manager.truncate(1, length)


def test_truncate_into_shared_block_raises() -> None:
    manager = BlockManager(2, 4, prefix_cache=True)
    shared = manager.allocate(1, [1, 2, 3, 4])
    manager.mark_computed(1, 4)
    manager.allocate(2, [1, 2, 3, 4])
    with pytest.raises(ValueError, match="shared"):
        manager.truncate(1, 2)
    assert manager.block_table(1) == manager.block_table(2) == shared
    assert manager.live_tokens() == 4


def test_uncacheable_tokens_are_never_shared() -> None:
    manager = BlockManager(3, 4, prefix_cache=True)
    manager.allocate(1, [1, 2])
    draft = manager.append_tokens(1, [3, 4], cacheable=False)
    other = manager.allocate(2, [1, 2, 3, 4])
    assert draft != other


def test_commit_hashes_full_blocks() -> None:
    manager = BlockManager(3, 4, prefix_cache=True)
    manager.allocate(1, [1, 2])
    first = manager.append_tokens(1, [3, 4, 5, 6, 7, 8], cacheable=False)
    manager.mark_computed(1, 8)
    manager.commit(1, 4)
    second = manager.allocate(2, [1, 2, 3, 4])
    assert second[0] == first[0]
    manager.commit(1, 8)
    third = manager.allocate(3, [1, 2, 3, 4, 5, 6, 7, 8])
    assert third == first


def test_rollback_then_new_token_keeps_other_sequence_intact() -> None:
    manager = BlockManager(4, 4, prefix_cache=True)
    slots: dict[int, int] = {}
    first = manager.allocate(1, [1, 2, 3, 4, 5, 6])
    manager.mark_computed(1, 6)
    other = manager.allocate(2, [1, 2, 3, 4, 9])
    for slot, token in zip(manager.slot_mapping(2, 0, 5), [1, 2, 3, 4, 9], strict=True):
        slots[slot] = token
    other_slots = manager.slot_mapping(2, 0, 5)
    manager.append_tokens(1, [7, 8, 10], cacheable=False)
    manager.truncate(1, 5)
    manager.commit(1, 5)
    assert manager.append_tokens(1, [11]) == first
    slots[manager.slot_mapping(1, 5, 1)[0]] = 11
    assert manager.block_table(2) == other
    assert [slots[slot] for slot in other_slots] == [1, 2, 3, 4, 9]


def test_prefix_hit_is_not_evicted_for_an_earlier_miss() -> None:
    manager = BlockManager(3, 2, prefix_cache=True)
    first = manager.allocate(1, [1, 2, 3, 4])
    manager.mark_computed(1, 4)
    manager.free(1)
    other = manager.allocate(2, [5, 6])
    manager.mark_computed(2, 2)
    manager.free(2)
    reused = manager.allocate(3, [1, 2, 8, 9, 10, 11])
    assert reused[0] == first[0]
    assert other[0] != reused[0]


def test_uncomputed_prefix_is_not_cached() -> None:
    manager = BlockManager(2, 2, prefix_cache=True)
    manager.allocate(1, [1, 2])
    manager.free(1)
    manager.allocate(2, [1, 2])
    assert manager.cache_stats().hit_blocks == 0
    assert manager.num_free_blocks == 1


def test_commit_does_not_publish_uncomputed_draft() -> None:
    manager = BlockManager(3, 2, prefix_cache=True)
    manager.allocate(1, [])
    first = manager.append_tokens(1, [1, 2], cacheable=False)
    manager.commit(1, 2)
    assert manager.allocate(2, [1, 2]) != first
    manager.mark_computed(1, 2)
    assert manager.allocate(3, [1, 2]) == first


def test_duplicate_computed_blocks_remain_discoverable() -> None:
    manager = BlockManager(3, 2, prefix_cache=True)
    first = manager.allocate(1, [1, 2])
    second = manager.allocate(2, [1, 2])
    assert first != second
    manager.mark_computed(1, 2)
    manager.mark_computed(2, 2)
    manager.truncate(1, 1)
    assert manager.allocate(3, [1, 2]) == second


def test_disabled_cache_does_not_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_hash(parent: bytes, tokens: object) -> bytes:
        raise AssertionError("hashing with prefix cache disabled")

    monkeypatch.setattr(block_manager, "_hash_block", unexpected_hash)
    manager = BlockManager(4, 2)
    manager.allocate(1, [1, 2])
    manager.append_tokens(1, [3, 4], cacheable=False)
    manager.commit(1, 4)
    manager.mark_computed(1, 4)


def test_cached_child_reserved_when_parent_evicted() -> None:
    manager = BlockManager(3, 2, prefix_cache=True)
    first = manager.allocate(1, [1, 2, 3, 4])
    manager.mark_computed(1, 4)
    manager.free(1)
    manager.allocate(2, [5, 6])
    manager.allocate(3, [7, 8])  # Evicts the parent, not its child.
    manager.mark_computed(3, 2)
    manager.free(3)  # Child is now the oldest evictable block.
    reused = manager.allocate(4, [1, 2, 3, 4])
    assert reused[1] == first[1]
    assert reused[0] != reused[1]
    assert manager.live_tokens([4]) == 2
    manager.mark_computed(4, 3)
    assert manager.live_tokens([4]) == 4


def test_duplicate_sequence_rejected_without_leaking_blocks() -> None:
    manager = BlockManager(2, 4)
    table = manager.allocate(1, [1])
    with pytest.raises(ValueError):
        manager.allocate(1, [2])
    assert manager.block_table(1) == table
    assert manager.num_free_blocks == 1
