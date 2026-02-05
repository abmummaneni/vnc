from __future__ import annotations

import json

import numpy as np

from ml_frontier_lab.challenges.vnc_dsl import (
    ProgramAST,
    default_safe_program,
    program_to_dsl,
    validate_program,
)
from ml_frontier_lab.challenges.vnc_evolve_code import DSLCampaignConfig, run_dsl_evolution_campaign
from ml_frontier_lab.challenges.vnc_llm_codegen import (
    DeterministicFallbackCodegen,
    MutationEdit,
    apply_mutation_edits,
    parse_mutation_json,
)
from ml_frontier_lab.challenges.vnc_matching import VNCData
from ml_frontier_lab.challenges.vnc_operators import OPERATOR_REGISTRY, OperatorContext


def _tiny_data() -> VNCData:
    n = 8
    male_ids = [f"m{i}" for i in range(n)]
    female_ids = [f"f{i}" for i in range(n)]

    # Ring-like directed graph with small weights.
    src = np.array([i for i in range(n)], dtype=np.int32)
    dst = np.array([(i + 1) % n for i in range(n)], dtype=np.int32)
    w = np.array([3 + (i % 3) for i in range(n)], dtype=np.int32)

    # Female graph mirrors male for deterministic baseline.
    fsrc = np.copy(src)
    fdst = np.copy(dst)
    fw = np.copy(w)

    keys = fsrc.astype(np.int64) * n + fdst.astype(np.int64)
    order = np.argsort(keys)

    rng = np.random.default_rng(0)
    male_features = rng.normal(size=(n, 6)).astype(np.float32)
    female_features = np.copy(male_features)

    return VNCData(
        male_ids=male_ids,
        female_ids=female_ids,
        male_to_idx={m: i for i, m in enumerate(male_ids)},
        female_to_idx={f: i for i, f in enumerate(female_ids)},
        benchmark_perm=np.arange(n, dtype=np.int32),
        male_src=src,
        male_dst=dst,
        male_w=w,
        female_keys=keys[order],
        female_w_sorted=fw[order],
        male_features=male_features,
        female_features=female_features,
    )


def test_dsl_roundtrip_and_validation() -> None:
    p = default_safe_program()
    raw = p.to_dict()
    p2 = ProgramAST.from_dict(raw)
    assert p2.to_dict() == raw
    assert validate_program(p2) == []
    dsl = program_to_dsl(p2)
    assert "INIT(" in dsl
    assert "PIPE(" in dsl


def test_llm_json_parse_and_apply_mutation() -> None:
    raw = json.dumps(
        {
            "edits": [
                {
                    "edit_type": "insert_op",
                    "target_path": "operator_pipeline",
                    "new_node_or_value": {"name": "TWO_OPT", "params": {"pair_trials": 40}},
                    "rationale": "add local improvement",
                    "expected_effect": "explore",
                },
                {
                    "edit_type": "tune_param",
                    "target_path": "budget_policy.max_swaps",
                    "new_node_or_value": 300,
                    "rationale": "more budget",
                    "expected_effect": "exploit",
                },
            ]
        }
    )
    edits = parse_mutation_json(raw)
    assert len(edits) == 2

    program = default_safe_program()
    mutated = apply_mutation_edits(program, edits)
    assert validate_program(mutated) == []
    assert mutated.budget_policy.max_swaps == 300
    assert any(op.name == "TWO_OPT" for op in mutated.operator_pipeline)


def test_mini_campaign_generates_artifacts(tmp_path) -> None:
    data = _tiny_data()
    cfg = DSLCampaignConfig(
        generations=2,
        population_size=8,
        elite_keep=3,
        novelty_keep=2,
        stagnation_window=2,
        seeds=[3],
        approx_filter_ratio=0.7,
        topk_finalists=3,
    )
    provider = DeterministicFallbackCodegen(seed=3)

    result = run_dsl_evolution_campaign(
        data=data,
        cfg=cfg,
        llm_provider=provider,
        output_dir=str(tmp_path / "campaign"),
    )

    assert (tmp_path / "campaign" / "program_archive.jsonl").exists()
    assert (tmp_path / "campaign" / "lineage.jsonl").exists()
    assert (tmp_path / "campaign" / "campaign_report.json").exists()
    assert (tmp_path / "campaign" / "top_programs").exists()

    best = result["best_candidate"]
    assert sorted(best.perm.tolist()) == list(range(data.n_nodes))


def test_all_operators_preserve_bijection() -> None:
    data = _tiny_data()
    rng = np.random.default_rng(7)
    male_sig = data.male_features @ np.array([1, 1, 1, 1, 1, 1], dtype=np.float32)
    female_sig = data.female_features @ np.array([1, 1, 1, 1, 1, 1], dtype=np.float32)
    male_order = np.argsort(male_sig)
    female_order = np.argsort(female_sig)
    target_perm = np.empty(data.n_nodes, dtype=np.int32)
    target_perm[male_order] = female_order

    order = np.argsort(male_sig)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order), dtype=order.dtype)
    male_rank = rank

    order_f = np.argsort(female_sig)
    rank_f = np.empty_like(order_f)
    rank_f[order_f] = np.arange(len(order_f), dtype=order_f.dtype)
    female_rank = rank_f

    ctx = OperatorContext(
        data=data,
        male_sig=male_sig,
        female_sig=female_sig,
        target_perm=target_perm,
        rng=rng,
        female_rank=female_rank,
        male_rank=male_rank,
    )
    candidates = np.arange(data.n_nodes, dtype=np.int32)

    for name, fn in OPERATOR_REGISTRY.items():
        perm = np.arange(data.n_nodes, dtype=np.int32)
        _ = fn(ctx, perm, candidates, {}, max_swaps=20)
        assert sorted(perm.tolist()) == list(range(data.n_nodes)), name
