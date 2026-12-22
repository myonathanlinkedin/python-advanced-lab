from typing import List, Tuple
import heapq
import math

from .types import BlockInfo, Candidate


def _optimal_block_size(n: int, vector_width: int) -> int:
    """
    Compute a hardware‑aware block size.

    The heuristic tries to keep the number of blocks close to the vector width
    while ensuring each block contains at least one element.
    """
    if vector_width <= 0:
        raise ValueError("vector_width must be positive")
    # Aim for roughly `vector_width` blocks; clamp to at least 1 element per block.
    block_cnt = max(1, min(vector_width, n))
    return max(1, math.ceil(n / block_cnt))


def _coarse_filter(data: List[float], block_size: int) -> List[BlockInfo]:
    """
    Stage‑1: Scan the data in blocks, record the maximum of each block.
    Returns a list of BlockInfo objects.
    """
    n = len(data)
    blocks: List[BlockInfo] = []
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        block_slice = data[start:end]
        # Find max in the block
        max_idx_local = max(range(len(block_slice)), key=block_slice.__getitem__)
        max_value = block_slice[max_idx_local]
        max_index = start + max_idx_local
        blocks.append(BlockInfo(start, end, max_value, max_index))
    return blocks


def _select_candidate_blocks(blocks: List[BlockInfo], k: int, overselect_factor: float = 2.0) -> List[BlockInfo]:
    """
    Stage‑2: Choose a subset of blocks that are likely to contain the global top‑k.
    We keep the blocks whose max values are among the top `ceil(k * overselect_factor)`.
    """
    if k <= 0:
        return []
    # Number of blocks to keep
    keep = min(len(blocks), math.ceil(k * overselect_factor))
    # Use heapq.nlargest for deterministic ordering
    top_blocks = heapq.nlargest(keep, blocks, key=lambda b: b.max_value)
    return top_blocks


def _gather_candidates(data: List[float], blocks: List[BlockInfo]) -> List[Candidate]:
    """
    Stage‑3: From the selected blocks, collect all elements as candidates.
    """
    candidates: List[Candidate] = []
    for blk in blocks:
        for idx in range(blk.start, blk.end):
            candidates.append(Candidate(idx, data[idx]))
    return candidates


def _exact_top_k(candidates: List[Candidate], k: int) -> List[Tuple[int, float]]:
    """
    Final stage: exact top‑k selection among the candidates using a min‑heap.
    Returns a list of (index, value) sorted descending by value.
    """
    if k <= 0:
        return []
    if k >= len(candidates):
        # Return all sorted
        sorted_all = sorted(((c.index, c.value) for c in candidates),
                            key=lambda iv: iv[1],
                            reverse=True)
        return sorted_all

    # Min‑heap of size k storing (value, index)
    heap: List[Tuple[float, int]] = []
    for cand in candidates:
        if len(heap) < k:
            heapq.heappush(heap, (cand.value, cand.index))
        else:
            if cand.value > heap[0][0]:
                heapq.heapreplace(heap, (cand.value, cand.index))
    # Extract and sort descending
    result = sorted(((idx, val) for val, idx in heap),
                    key=lambda iv: iv[1],
                    reverse=True)
    return result


def multi_stage_top_k(data: List[float],
                      k: int,
                      vector_width: int = 64,
                      overselect_factor: float = 2.0) -> List[Tuple[int, float]]:
    """
    Public API: Approximate top‑k selection with a multi‑stage pipeline.

    Parameters
    ----------
    data: List[float]
        Input vector.
    k: int
        Number of top elements to return.
    vector_width: int, optional
        Simulated vector width of the target hardware. Influences block size.
    overselect_factor: float, optional
        Multiplier controlling how many blocks survive the coarse filter.

    Returns
    -------
    List[Tuple[int, float]]
        List of (original_index, value) sorted by descending value.
    """
    if k < 0:
        raise ValueError("k must be non‑negative")
    if not data:
        return []

    n = len(data)
    block_size = _optimal_block_size(n, vector_width)

    # Stage 1: coarse block max extraction
    blocks = _coarse_filter(data, block_size)

    # Stage 2: select promising blocks
    promising_blocks = _select_candidate_blocks(blocks, k, overselect_factor)

    # Stage 3: gather all elements from promising blocks
    candidates = _gather_candidates(data, promising_blocks)

    # Stage 4: exact top‑k among candidates
    topk = _exact_top_k(candidates, k)
    return topk
