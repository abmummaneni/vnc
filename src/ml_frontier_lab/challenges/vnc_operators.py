from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ml_frontier_lab.challenges.vnc_matching import VNCData


@dataclass
class OperatorContext:
    data: VNCData
    male_sig: np.ndarray
    female_sig: np.ndarray
    target_perm: np.ndarray
    rng: np.random.Generator
    female_rank: np.ndarray
    male_rank: np.ndarray


def _build_inverse(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=perm.dtype)
    return inv


def _swap_males(perm: np.ndarray, inv_perm: np.ndarray, male_a: int, male_b: int) -> None:
    if male_a == male_b:
        return
    female_a = int(perm[male_a])
    female_b = int(perm[male_b])
    perm[male_a] = female_b
    perm[male_b] = female_a
    inv_perm[female_a] = male_b
    inv_perm[female_b] = male_a


def _swap_to_desired_female(perm: np.ndarray, inv_perm: np.ndarray, male_idx: int, female_idx: int) -> bool:
    owner = int(inv_perm[female_idx])
    if owner == male_idx:
        return False
    current = int(perm[male_idx])
    perm[male_idx] = female_idx
    perm[owner] = current
    inv_perm[female_idx] = male_idx
    inv_perm[current] = owner
    return True


def _estimate_pair_gain(ctx: OperatorContext, perm: np.ndarray, i: int, j: int) -> float:
    """Fast heuristic gain estimate for swapping two male assignments."""
    fi = int(perm[i])
    fj = int(perm[j])

    before = abs(ctx.male_sig[i] - ctx.female_sig[fi]) + abs(ctx.male_sig[j] - ctx.female_sig[fj])
    after = abs(ctx.male_sig[i] - ctx.female_sig[fj]) + abs(ctx.male_sig[j] - ctx.female_sig[fi])
    return float(before - after)


def op_rank_swap(
    ctx: OperatorContext,
    perm: np.ndarray,
    candidates: np.ndarray,
    params: dict,
    max_swaps: int,
) -> int:
    alpha = float(params.get("alpha", 1.0))
    local_budget = int(params.get("swap_budget", max_swaps))
    budget = int(min(max_swaps, max(0, local_budget)))
    if budget <= 0:
        return 0

    inv_perm = _build_inverse(perm)
    rank_gap = np.abs(ctx.female_rank[perm] - ctx.male_rank).astype(np.float32)
    signature_gap = np.abs(ctx.male_sig - ctx.female_sig[perm]).astype(np.float32)
    priority = rank_gap + alpha * signature_gap

    ordered = candidates[np.argsort(priority[candidates])[::-1]]
    swaps = 0
    for male_idx in ordered:
        if swaps >= budget:
            break
        desired_female = int(ctx.target_perm[male_idx])
        changed = _swap_to_desired_female(perm, inv_perm, int(male_idx), desired_female)
        if changed:
            swaps += 1
    return swaps


def op_edge_gain_greedy(
    ctx: OperatorContext,
    perm: np.ndarray,
    candidates: np.ndarray,
    params: dict,
    max_swaps: int,
) -> int:
    pair_trials = int(params.get("pair_trials", 64))
    candidate_width = int(params.get("candidate_width", len(candidates)))
    if len(candidates) <= 1 or max_swaps <= 0:
        return 0

    pool = candidates[: max(2, min(len(candidates), candidate_width))]
    inv_perm = _build_inverse(perm)
    swaps = 0

    for _ in range(pair_trials):
        if swaps >= max_swaps:
            break
        i, j = ctx.rng.choice(pool, size=2, replace=False)
        gain = _estimate_pair_gain(ctx, perm, int(i), int(j))
        if gain > 0.0:
            _swap_males(perm, inv_perm, int(i), int(j))
            swaps += 1
    return swaps


def op_two_opt(
    ctx: OperatorContext,
    perm: np.ndarray,
    candidates: np.ndarray,
    params: dict,
    max_swaps: int,
) -> int:
    pair_trials = int(params.get("pair_trials", 48))
    if len(candidates) <= 1 or max_swaps <= 0:
        return 0

    inv_perm = _build_inverse(perm)
    swaps = 0
    for _ in range(pair_trials):
        if swaps >= max_swaps:
            break
        i, j = ctx.rng.choice(candidates, size=2, replace=False)
        if _estimate_pair_gain(ctx, perm, int(i), int(j)) > 0.0:
            _swap_males(perm, inv_perm, int(i), int(j))
            swaps += 1
    return swaps


def op_cycle_rewire(
    ctx: OperatorContext,
    perm: np.ndarray,
    candidates: np.ndarray,
    params: dict,
    max_swaps: int,
) -> int:
    cycle_len = int(params.get("cycle_len", 3))
    trials = int(params.get("trials", 20))
    if cycle_len < 3 or len(candidates) < cycle_len or max_swaps <= 0:
        return 0

    swaps = 0
    inv_perm = _build_inverse(perm)
    for _ in range(trials):
        if swaps >= max_swaps:
            break
        cycle = ctx.rng.choice(candidates, size=cycle_len, replace=False)

        before = 0.0
        after = 0.0
        female_current = [int(perm[int(m)]) for m in cycle]
        female_rotated = female_current[1:] + female_current[:1]

        for male_idx, f_before, f_after in zip(cycle.tolist(), female_current, female_rotated):
            before += abs(ctx.male_sig[male_idx] - ctx.female_sig[f_before])
            after += abs(ctx.male_sig[male_idx] - ctx.female_sig[f_after])

        if before <= after:
            continue

        # Apply cycle by desired female re-assignment via swap primitives.
        for male_idx, desired_female in zip(cycle.tolist(), female_rotated):
            _swap_to_desired_female(perm, inv_perm, int(male_idx), int(desired_female))
        swaps += cycle_len - 1

    return int(min(swaps, max_swaps))


def op_region_repair(
    ctx: OperatorContext,
    perm: np.ndarray,
    candidates: np.ndarray,
    params: dict,
    max_swaps: int,
) -> int:
    count = int(params.get("count", min(64, len(candidates))))
    if max_swaps <= 0 or len(candidates) == 0:
        return 0

    local = candidates[: max(1, min(len(candidates), count))]
    inv_perm = _build_inverse(perm)

    # Build local rank-matching target.
    local_male_sig = ctx.male_sig[local]
    local_female_indices = perm[local]
    local_female_sig = ctx.female_sig[local_female_indices]

    male_order = np.argsort(local_male_sig)
    female_order = np.argsort(local_female_sig)
    male_sorted = local[male_order]
    female_sorted = local_female_indices[female_order]

    swaps = 0
    for male_idx, desired_female in zip(male_sorted.tolist(), female_sorted.tolist()):
        if swaps >= max_swaps:
            break
        if _swap_to_desired_female(perm, inv_perm, int(male_idx), int(desired_female)):
            swaps += 1

    return swaps


OPERATOR_REGISTRY: dict[str, Callable[[OperatorContext, np.ndarray, np.ndarray, dict, int], int]] = {
    "RANK_SWAP": op_rank_swap,
    "EDGE_GAIN_GREEDY": op_edge_gain_greedy,
    "TWO_OPT": op_two_opt,
    "CYCLE_REWIRE": op_cycle_rewire,
    "REGION_REPAIR": op_region_repair,
}
