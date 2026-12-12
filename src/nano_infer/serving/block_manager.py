"""Manage paged KV blocks and content-addressed prefix reuse."""

from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from hashlib import blake2b
from itertools import islice


class OutOfBlocksError(Exception):
    """Signal that the KV block pool cannot satisfy a request."""


@dataclass(frozen=True)
class PrefixCacheStats:
    """Count full-block prefix cache lookups and hits."""

    queried_blocks: int
    hit_blocks: int


@dataclass
class _Sequence:
    tokens: list[int] = field(default_factory=list)
    blocks: list[int] = field(default_factory=list)
    hashes: list[bytes] = field(default_factory=list)
    verified: int = 0
    computed: int = 0
    published: int = 0
    reused_prefix: int = 0
    reused_blocks: set[int] = field(default_factory=set)


def _hash_block(parent: bytes, tokens: Sequence[int]) -> bytes:
    digest = blake2b(digest_size=16)
    digest.update(parent)
    for token in tokens:
        digest.update(token.to_bytes(8, byteorder="little", signed=True))
    return digest.digest()


class BlockManager:
    """Allocate physical blocks, retaining unused full prefixes for reuse."""

    def __init__(self, num_blocks: int, block_size: int, prefix_cache: bool = False) -> None:
        if num_blocks < 0 or block_size <= 0:
            raise ValueError("num_blocks must be non-negative and block_size must be positive")
        self._block_size = block_size
        self._prefix_cache = prefix_cache
        self._free: deque[int] = deque(range(num_blocks))
        self._cached_free: OrderedDict[int, None] = OrderedDict()
        self._refs = [0] * num_blocks
        self._block_hash: dict[int, bytes] = {}
        self._cache: dict[bytes, dict[int, None]] = {}
        self._sequences: dict[int, _Sequence] = {}
        self._queried = 0
        self._hits = 0

    @property
    def num_free_blocks(self) -> int:
        """Return the number of immediately available or evictable blocks."""
        return len(self._free) + len(self._cached_free)

    def can_allocate(self, num_tokens: int) -> bool:
        """Report whether enough blocks are available without prefix reuse."""
        if num_tokens < 0:
            raise ValueError("num_tokens must be non-negative")
        return (num_tokens + self._block_size - 1) // self._block_size <= self.num_free_blocks

    def _forget(self, block: int) -> None:
        digest = self._block_hash.pop(block, None)
        if digest is not None:
            blocks = self._cache[digest]
            del blocks[block]
            if not blocks:
                del self._cache[digest]

    def _take(self) -> int:
        if self._free:
            return self._free.popleft()
        block, _ = self._cached_free.popitem(last=False)
        self._forget(block)
        return block

    def _release(self, block: int) -> None:
        self._refs[block] -= 1
        if self._refs[block] == 0:
            if block in self._block_hash:
                self._cached_free[block] = None
            else:
                self._free.append(block)

    def _remember(self, block: int, digest: bytes) -> None:
        if block not in self._block_hash:
            self._cache.setdefault(digest, {})[block] = None
            self._block_hash[block] = digest

    def _publish(self, sequence: _Sequence) -> None:
        limit = min(len(sequence.hashes), sequence.computed // self._block_size)
        while sequence.published < limit:
            index = sequence.published
            self._remember(sequence.blocks[index], sequence.hashes[index])
            sequence.published += 1

    def _extend(
        self,
        sequence: _Sequence,
        token_ids: Sequence[int],
        cacheable: bool,
        allocation: bool = False,
    ) -> None:
        tokens = list(token_ids)
        size = self._block_size
        old_len = len(sequence.tokens)
        if cacheable and tokens and sequence.verified != old_len:
            raise ValueError(
                "commit or truncate unverified tokens before appending cacheable tokens"
            )
        offset = old_len % size
        parent = sequence.hashes[-1] if sequence.hashes else b""
        hashes: list[bytes] = []

        if offset:
            partial = sequence.tokens[-offset:] + tokens[: size - offset]
            if self._prefix_cache and cacheable and len(partial) == size:
                parent = _hash_block(parent, partial)
                hashes.append(parent)
            consumed = min(size - offset, len(tokens))
        else:
            consumed = 0

        new_blocks: list[tuple[bytes | None, list[int], int | None]] = []
        queried = hits = 0
        for start in range(consumed, len(tokens), size):
            chunk = tokens[start : start + size]
            digest = None
            cached = None
            if self._prefix_cache and cacheable and len(chunk) == size:
                parent = _hash_block(parent, chunk)
                digest = parent
                hashes.append(digest)
                queried += 1
                candidates = self._cache.get(digest)
                if candidates:
                    cached = next(iter(candidates))
                    hits += 1
            new_blocks.append((digest, chunk, cached))

        reserved = {
            block for _, _, block in new_blocks if block is not None and self._refs[block] == 0
        }
        misses = sum(block is None for _, _, block in new_blocks)
        if misses > self.num_free_blocks - len(reserved):
            raise OutOfBlocksError("not enough KV blocks")

        if allocation:
            for _, chunk, cached in new_blocks:
                if cached is None or len(chunk) != size:
                    break
                sequence.reused_prefix += size
            sequence.computed = sequence.reused_prefix
            sequence.published = sequence.reused_prefix // size

        for block in reserved:
            del self._cached_free[block]
        for _, _, cached in new_blocks:
            block = cached if cached is not None else self._take()
            self._refs[block] += 1
            if cached is not None:
                sequence.reused_blocks.add(len(sequence.blocks))
            sequence.blocks.append(block)
        sequence.tokens.extend(tokens)
        sequence.hashes.extend(hashes)
        if cacheable and tokens:
            sequence.verified = len(sequence.tokens)
        self._queried += queried
        self._hits += hits

    def allocate(self, seq_id: int, token_ids: Sequence[int]) -> list[int]:
        """Allocate a sequence and return its complete physical block table."""
        if seq_id in self._sequences:
            raise ValueError(f"sequence {seq_id} already exists")
        sequence = _Sequence()
        self._extend(sequence, token_ids, cacheable=True, allocation=True)
        self._sequences[seq_id] = sequence
        return sequence.blocks.copy()

    def append_tokens(
        self, seq_id: int, token_ids: Sequence[int], cacheable: bool = True
    ) -> list[int]:
        """Append tokens, optionally keeping draft tokens out of the prefix cache."""
        sequence = self._sequences[seq_id]
        self._extend(sequence, token_ids, cacheable)
        return sequence.blocks.copy()

    def commit(self, seq_id: int, num_tokens: int) -> None:
        """Mark a sequence prefix verified and cache its newly complete blocks."""
        sequence = self._sequences[seq_id]
        if num_tokens < sequence.verified or num_tokens > len(sequence.tokens):
            raise ValueError("num_tokens must extend the verified prefix within the sequence")
        if self._prefix_cache:
            size = self._block_size
            parent = sequence.hashes[-1] if sequence.hashes else b""
            for index in range(len(sequence.hashes), num_tokens // size):
                parent = _hash_block(parent, sequence.tokens[index * size : (index + 1) * size])
                sequence.hashes.append(parent)
        sequence.verified = num_tokens
        if self._prefix_cache:
            self._publish(sequence)

    def mark_computed(self, seq_id: int, num_tokens: int) -> None:
        """Mark a computed prefix after a forward pass, publishing verified full blocks."""
        sequence = self._sequences[seq_id]
        if num_tokens < sequence.computed or num_tokens > len(sequence.tokens):
            raise ValueError("num_tokens must extend the computed prefix within the sequence")
        sequence.computed = num_tokens
        if self._prefix_cache:
            self._publish(sequence)

    def truncate(self, seq_id: int, new_len: int) -> list[int]:
        """Remove trailing tokens and release blocks no longer in the sequence."""
        sequence = self._sequences[seq_id]
        if new_len < 0 or new_len > len(sequence.tokens):
            raise ValueError("new_len must be within the current sequence")
        keep = (new_len + self._block_size - 1) // self._block_size
        if new_len < len(sequence.tokens) and new_len % self._block_size:
            block = sequence.blocks[keep - 1]
            if self._refs[block] > 1:
                raise ValueError("cannot roll back into a block shared with another sequence")
            self._forget(block)
            sequence.reused_blocks.discard(keep - 1)
        sequence.reused_blocks = {index for index in sequence.reused_blocks if index < keep}
        for block in sequence.blocks[keep:]:
            self._release(block)
        del sequence.blocks[keep:]
        del sequence.tokens[new_len:]
        del sequence.hashes[new_len // self._block_size :]
        sequence.verified = min(sequence.verified, new_len)
        sequence.computed = min(sequence.computed, new_len)
        sequence.published = min(sequence.published, new_len // self._block_size)
        return sequence.blocks.copy()

    def free(self, seq_id: int) -> None:
        """Release all blocks belonging to a sequence."""
        sequence = self._sequences.pop(seq_id)
        for block in sequence.blocks:
            self._release(block)

    def block_table(self, seq_id: int) -> list[int]:
        """Return a copy of the sequence's physical block table."""
        return self._sequences[seq_id].blocks.copy()

    def computed_prefix(self, seq_id: int) -> int:
        """Return the contiguous, already-computed prefix reused at allocation."""
        return self._sequences[seq_id].reused_prefix

    def slot_mapping(self, seq_id: int, start: int, num_tokens: int) -> list[int]:
        """Map a range of live tokens to flat KV pool slot numbers."""
        sequence = self._sequences[seq_id]
        if start < 0 or num_tokens < 0 or start + num_tokens > len(sequence.tokens):
            raise ValueError("slot range must be within the current sequence")
        size = self._block_size
        return [
            sequence.blocks[pos // size] * size + pos % size
            for pos in range(start, start + num_tokens)
        ]

    def writable_slot_mapping(self, seq_id: int, start: int, num_tokens: int) -> list[int]:
        """Map writable tokens to slots, masking every reused block as read-only."""
        sequence = self._sequences[seq_id]
        if start < 0 or num_tokens < 0 or start + num_tokens > len(sequence.tokens):
            raise ValueError("slot range must be within the current sequence")
        size = self._block_size
        return [
            -1
            if pos // size in sequence.reused_blocks
            else sequence.blocks[pos // size] * size + pos % size
            for pos in range(start, start + num_tokens)
        ]

    def allocated_slots(self) -> int:
        """Count physical slots belonging to at least one live sequence."""
        return (len(self._refs) - self.num_free_blocks) * self._block_size

    def live_tokens(self, seq_ids: Sequence[int] | None = None) -> int:
        """Count computed physical slots of live sequences, counting shared slots once."""
        full_blocks: set[int] = set()
        partial_blocks: dict[int, int] = {}
        size = self._block_size
        sequences = (
            self._sequences.values()
            if seq_ids is None
            else (self._sequences[seq_id] for seq_id in seq_ids)
        )
        for sequence in sequences:
            full, tail = divmod(sequence.computed, size)
            full_blocks.update(islice(sequence.blocks, full))
            # Reused blocks are already computed, even after a miss in the prefix.
            full_blocks.update(sequence.blocks[i] for i in sequence.reused_blocks if i >= full)
            if tail:
                block = sequence.blocks[full]
                partial_blocks[block] = max(partial_blocks.get(block, 0), tail)
        return len(full_blocks) * size + sum(
            count for block, count in partial_blocks.items() if block not in full_blocks
        )

    def cache_stats(self) -> PrefixCacheStats:
        """Return cumulative full-block prefix lookup statistics."""
        return PrefixCacheStats(self._queried, self._hits)
