import hashlib
import math
from typing import Set

from custom_types import MinHashParams, MinHashSketch

def get_kmers(seq: str, k: int) -> Set[str]:
    """Return the set of all k-mers in the sequence."""
    if k <= 0 or len(seq) < k:
        return set()
    return {seq[i:i+k] for i in range(len(seq) - k + 1)}

def _hash_kmer(kmer: str, seed: int) -> int:
    """Deterministic hash of a k-mer with a given seed."""
    h = hashlib.sha256()
    h.update(seed.to_bytes(8, 'little', signed=False))
    h.update(kmer.encode('utf-8'))
    # Use first 8 bytes for a 64-bit integer
    return int.from_bytes(h.digest()[:8], 'little', signed=False)

def compute_min_hashes(kmers: Set[str], params: MinHashParams) -> MinHashSketch:
    """Compute the MinHash sketch for a set of k-mers."""
    min_hashes: list[int] = [None] * params.num_hashes
    for kmer in kmers:
        for i in range(params.num_hashes):
            h = _hash_kmer(kmer, params.seed + i)
            if min_hashes[i] is None or h < min_hashes[i]:
                min_hashes[i] = h
    # If no k-mers, fill with maximum 64-bit value
    for i in range(params.num_hashes):
        if min_hashes[i] is None:
            min_hashes[i] = 2**64 - 1
    return MinHashSketch(min_hashes=min_hashes)

def jaccard_from_sketches(s1: MinHashSketch, s2: MinHashSketch) -> float:
    """Estimate Jaccard similarity from two MinHash sketches."""
    assert len(s1.min_hashes) == len(s2.min_hashes), "Sketch sizes must match."
    matches = sum(1 for a, b in zip(s1.min_hashes, s2.min_hashes) if a == b)
    return matches / len(s1.min_hashes)

def mash_distance(jaccard: float, k: int) -> float:
    """Compute Mash distance from Jaccard similarity."""
    if jaccard <= 0.0:
        return 1.0
    if jaccard >= 1.0:
        return 0.0
    return -1.0 / k * math.log(1.0 - jaccard)

def compute_distance(seq1: str, seq2: str, params: MinHashParams) -> float:
    """Compute Mash distance between two sequences."""
    kmers1 = get_kmers(seq1, params.kmer_size)
    kmers2 = get_kmers(seq2, params.kmer_size)
    if not kmers1 or not kmers2:
        return 1.0
    sketch1 = compute_min_hashes(kmers1, params)
    sketch2 = compute_min_hashes(kmers2, params)
    j = jaccard_from_sketches(sketch1, sketch2)
    return mash_distance(j, params.kmer_size)
