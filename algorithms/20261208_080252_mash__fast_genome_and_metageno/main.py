import math
from custom_types import MinHashParams
from engine import compute_distance, get_kmers, jaccard_from_sketches, mash_distance, compute_min_hashes

def _assert_close(a: float, b: float, tol: float = 1e-6) -> None:
    assert abs(a - b) <= tol, f"Expected {a} ≈ {b} within tolerance {tol}"

def run_tests() -> None:
    params = MinHashParams(kmer_size=3, num_hashes=200, seed=123)

    # Test identical sequences
    seq = "ACGTACGTACGT"
    dist = compute_distance(seq, seq, params)
    _assert_close(dist, 0.0)

    # Test sequences with no overlap
    seq1 = "AAAAAA"
    seq2 = "TTTTTT"
    dist = compute_distance(seq1, seq2, params)
    _assert_close(dist, 1.0)

    # Test partial overlap
    seq_a = "ACGTACGT"
    seq_b = "ACGTGGGG"
    kmers_a = get_kmers(seq_a, params.kmer_size)
    kmers_b = get_kmers(seq_b, params.kmer_size)
    expected_j = len(kmers_a & kmers_b) / len(kmers_a | kmers_b)
    expected_dist = mash_distance(expected_j, params.kmer_size)
    dist = compute_distance(seq_a, seq_b, params)
    _assert_close(dist, expected_dist)

    # Test empty sequence
    dist = compute_distance("", "ACGT", params)
    _assert_close(dist, 1.0)

    # Test get_kmers edge cases
    assert get_kmers("AC", 3) == set()
    assert get_kmers("", 1) == set()

    # Test compute_min_hashes determinism
    sketch1 = compute_min_hashes(kmers_a, params)
    sketch2 = compute_min_hashes(kmers_a, params)
    assert sketch1.min_hashes == sketch2.min_hashes

    # Test jaccard_from_sketches
    j = jaccard_from_sketches(sketch1, sketch2)
    _assert_close(j, 1.0)

    # Test jaccard_from_sketches with different sketches
    sketch3 = compute_min_hashes(kmers_b, params)
    j_diff = jaccard_from_sketches(sketch1, sketch3)
    assert 0.0 <= j_diff <= 1.0

    # Test mash_distance bounds
    assert mash_distance(0.0, params.kmer_size) == 1.0
    assert mash_distance(1.0, params.kmer_size) == 0.0
    assert 0.0 < mash_distance(0.5, params.kmer_size) < 1.0

    # Test symmetry
    dist_ab = compute_distance(seq_a, seq_b, params)
    dist_ba = compute_distance(seq_b, seq_a, params)
    _assert_close(dist_ab, dist_ba)

    # Test distance range
    assert 0.0 <= dist <= 1.0

    print("All tests passed.")

if __name__ == "__main__":
    run_tests()
    # Demo: compute distance between two sample sequences
    demo_params = MinHashParams(kmer_size=5, num_hashes=100, seed=42)
    seq1 = "AGCTTAGCTAGCTTACGATCG"
    seq2 = "CGATCGATCGATCGTACGATC"
    demo_dist = compute_distance(seq1, seq2, demo_params)
    print(f"Demo Mash distance between sequences: {demo_dist:.6f}")
