from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from ml_frontier_lab.challenges.vnc_dsl import ProgramAST
from ml_frontier_lab.challenges.vnc_matching import VNCData
from ml_frontier_lab.challenges.vnc_operators import OPERATOR_REGISTRY, OperatorContext


@dataclass
class ProgramRunResult:
    perm: np.ndarray
    swaps_used: int
    estimate_gain: float
    runtime_seconds: float


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(values), dtype=order.dtype)
    return rank


def _normalized_weights(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.ones_like(vec) / np.sqrt(len(vec))
    return vec / norm


def _build_signatures(data: VNCData, weight_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dim = data.male_features.shape[1]
    base = np.linspace(1.0, 2.0, dim, dtype=np.float32)
    weights = _normalized_weights(base * float(weight_scale))
    male_sig = data.male_features @ weights
    female_sig = data.female_features @ weights

    male_order = np.argsort(male_sig)
    female_order = np.argsort(female_sig)
    target_perm = np.empty(data.n_nodes, dtype=np.int32)
    target_perm[male_order] = female_order
    return male_sig, female_sig, target_perm


def _select_candidates(
    data: VNCData,
    perm: np.ndarray,
    selector_name: str,
    selector_params: dict,
    male_sig: np.ndarray,
    female_sig: np.ndarray,
    male_rank: np.ndarray,
    female_rank: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    count = int(selector_params.get("count", 256))
    count = max(8, min(data.n_nodes, count))

    if selector_name == "random":
        return rng.choice(data.n_nodes, size=count, replace=False).astype(np.int32)

    # top_gap selector
    rank_gap = np.abs(female_rank[perm] - male_rank).astype(np.float32)
    sig_gap = np.abs(male_sig - female_sig[perm])
    priority = rank_gap + sig_gap
    top = np.argsort(priority)[::-1][:count]
    return top.astype(np.int32)


def _estimate_objective(male_sig: np.ndarray, female_sig: np.ndarray, perm: np.ndarray) -> float:
    return float(np.abs(male_sig - female_sig[perm]).mean())


def execute_program(
    data: VNCData,
    program: ProgramAST,
    rng: np.random.Generator,
) -> ProgramRunResult:
    t0 = time.time()

    weight_scale = float(program.init_strategy.params.get("weight_scale", 1.0))
    male_sig, female_sig, target_perm = _build_signatures(data, weight_scale)

    if program.init_strategy.strategy == "signature_rank":
        perm = np.copy(target_perm)
    else:
        perm = np.copy(data.benchmark_perm)

    male_rank = _rank(male_sig)
    female_rank = _rank(female_sig)

    candidates = _select_candidates(
        data=data,
        perm=perm,
        selector_name=program.candidate_selector.strategy,
        selector_params=program.candidate_selector.params,
        male_sig=male_sig,
        female_sig=female_sig,
        male_rank=male_rank,
        female_rank=female_rank,
        rng=rng,
    )

    context = OperatorContext(
        data=data,
        male_sig=male_sig,
        female_sig=female_sig,
        target_perm=target_perm,
        rng=rng,
        female_rank=female_rank,
        male_rank=male_rank,
    )

    swaps_left = int(program.budget_policy.max_swaps)
    swaps_used = 0

    estimate_before = _estimate_objective(male_sig, female_sig, perm)
    accepted_perm = np.copy(perm)

    for op in program.operator_pipeline:
        if swaps_left <= 0:
            break
        fn = OPERATOR_REGISTRY.get(op.name)
        if fn is None:
            continue

        candidate_perm = np.copy(accepted_perm)
        spent = fn(context, candidate_perm, candidates, op.params, swaps_left)
        spent = int(max(0, min(swaps_left, spent)))

        accept_rule = program.acceptance_rule.rule
        if accept_rule == "always":
            accepted_perm = candidate_perm
            swaps_used += spent
            swaps_left -= spent
            continue

        est_prev = _estimate_objective(male_sig, female_sig, accepted_perm)
        est_next = _estimate_objective(male_sig, female_sig, candidate_perm)
        min_gain = float(program.acceptance_rule.params.get("min_gain", 0.0))
        improvement = est_prev - est_next

        if improvement >= min_gain:
            accepted_perm = candidate_perm
            swaps_used += spent
            swaps_left -= spent

    estimate_after = _estimate_objective(male_sig, female_sig, accepted_perm)
    return ProgramRunResult(
        perm=accepted_perm,
        swaps_used=swaps_used,
        estimate_gain=float(estimate_before - estimate_after),
        runtime_seconds=time.time() - t0,
    )
