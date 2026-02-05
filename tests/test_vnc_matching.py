from __future__ import annotations

import numpy as np

from ml_frontier_lab.challenges import vnc_matching
from ml_frontier_lab.challenges.vnc_matching import (
    VNCData,
    VNCGenome,
    build_perm_from_genome,
    fetch_leaderboard_top,
    score_alignment,
)


def test_score_alignment_toy_case() -> None:
    data = VNCData(
        male_ids=["m1", "m2"],
        female_ids=["f1", "f2"],
        male_to_idx={"m1": 0, "m2": 1},
        female_to_idx={"f1": 0, "f2": 1},
        benchmark_perm=np.array([0, 1], dtype=np.int32),
        male_src=np.array([0, 1], dtype=np.int32),
        male_dst=np.array([1, 0], dtype=np.int32),
        male_w=np.array([5, 2], dtype=np.int32),
        female_keys=np.array([1, 2], dtype=np.int64),
        female_w_sorted=np.array([4, 3], dtype=np.int32),
        male_features=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
        female_features=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
    )

    # edge (0->1): min(5,4)=4; edge (1->0): min(2,3)=2 => 6
    assert score_alignment(data, np.array([0, 1], dtype=np.int32)) == 6


def test_build_perm_from_genome_is_bijection() -> None:
    n = 6
    data = VNCData(
        male_ids=[f"m{i}" for i in range(n)],
        female_ids=[f"f{i}" for i in range(n)],
        male_to_idx={f"m{i}": i for i in range(n)},
        female_to_idx={f"f{i}": i for i in range(n)},
        benchmark_perm=np.arange(n, dtype=np.int32),
        male_src=np.array([0, 1, 2], dtype=np.int32),
        male_dst=np.array([1, 2, 3], dtype=np.int32),
        male_w=np.array([1, 1, 1], dtype=np.int32),
        female_keys=np.array([1, 8, 15], dtype=np.int64),
        female_w_sorted=np.array([1, 1, 1], dtype=np.int32),
        male_features=np.random.default_rng(0).normal(size=(n, 6)).astype(np.float32),
        female_features=np.random.default_rng(1).normal(size=(n, 6)).astype(np.float32),
    )

    genome = VNCGenome(
        weights=np.array([1.0, -0.2, 0.5, 0.0, 0.1, -0.1], dtype=np.float32),
        swap_budget=3,
        mutation_scale=0.7,
    )
    perm = build_perm_from_genome(data, genome)
    assert sorted(perm.tolist()) == list(range(n))


def test_fetch_leaderboard_top_parser() -> None:
    class _Resp:
        def __init__(self, body: str) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body.encode("utf-8")

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:
            return None

    html = """
    <table>
      <tr><th>Submitted</th><th>Name</th><th>Alignment Score</th></tr>
      <tr>
        <td style='color: orange'>2025-12-19</td>
        <td>After School</td>
        <td>5,853,928</td>
      </tr>
    </table>
    """

    original = vnc_matching.urlopen
    try:
        vnc_matching.urlopen = lambda _url: _Resp(html)
        top = fetch_leaderboard_top("https://example.com")
        assert top.submitted_date == "2025-12-19"
        assert top.name == "After School"
        assert top.score == 5853928
    finally:
        vnc_matching.urlopen = original
