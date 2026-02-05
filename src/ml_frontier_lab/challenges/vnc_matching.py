from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import gzip
import json
from pathlib import Path
import re
from typing import Any
from urllib.request import urlopen

import numpy as np


@dataclass
class VNCData:
    male_ids: list[str]
    female_ids: list[str]
    male_to_idx: dict[str, int]
    female_to_idx: dict[str, int]
    benchmark_perm: np.ndarray
    male_src: np.ndarray
    male_dst: np.ndarray
    male_w: np.ndarray
    female_keys: np.ndarray
    female_w_sorted: np.ndarray
    male_features: np.ndarray
    female_features: np.ndarray

    @property
    def n_nodes(self) -> int:
        return len(self.male_ids)


@dataclass
class VNCGenome:
    weights: np.ndarray
    swap_budget: int
    mutation_scale: float


@dataclass
class VNCEvolutionConfig:
    generations: int = 12
    population_size: int = 10
    elite_size: int = 3
    seed: int = 11


@dataclass
class LeaderboardTop:
    submitted_date: str
    name: str
    score: int


def _read_mapping(path: str) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    male_ids: list[str] = []
    female_ids: list[str] = []
    pairs: list[tuple[str, str]] = []
    with gzip.open(path, "rt") as handle:
        reader = csv.reader(handle)
        next(reader)
        for male, female in reader:
            male_ids.append(male)
            female_ids.append(female)
            pairs.append((male, female))
    return male_ids, female_ids, pairs


def _unique_in_order(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _read_graph(
    path: str,
    src_lookup: dict[str, int],
    dst_lookup: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    src: list[int] = []
    dst: list[int] = []
    weight: list[int] = []
    with gzip.open(path, "rt") as handle:
        reader = csv.reader(handle)
        next(reader)
        for src_id, dst_id, edge_w in reader:
            src_i = src_lookup.get(src_id)
            if src_i is None:
                continue
            dst_i = dst_lookup.get(dst_id)
            if dst_i is None:
                continue
            src.append(src_i)
            dst.append(dst_i)
            weight.append(int(edge_w))

    return (
        np.asarray(src, dtype=np.int32),
        np.asarray(dst, dtype=np.int32),
        np.asarray(weight, dtype=np.int32),
    )


def _build_features(src: np.ndarray, dst: np.ndarray, w: np.ndarray, n_nodes: int) -> np.ndarray:
    out_degree = np.bincount(src, minlength=n_nodes)
    in_degree = np.bincount(dst, minlength=n_nodes)
    out_weight = np.bincount(src, weights=w, minlength=n_nodes)
    in_weight = np.bincount(dst, weights=w, minlength=n_nodes)

    log_out_degree = np.log1p(out_degree)
    log_in_degree = np.log1p(in_degree)
    log_out_weight = np.log1p(out_weight)
    log_in_weight = np.log1p(in_weight)

    out_weight_safe = np.where(out_weight > 0, out_weight, 1.0)
    in_weight_safe = np.where(in_weight > 0, in_weight, 1.0)

    out_neighbor_strength = np.bincount(
        src,
        weights=w * log_out_weight[dst],
        minlength=n_nodes,
    ) / out_weight_safe
    in_neighbor_strength = np.bincount(
        dst,
        weights=w * log_in_weight[src],
        minlength=n_nodes,
    ) / in_weight_safe

    features = np.vstack(
        [
            log_out_weight,
            log_in_weight,
            log_out_degree,
            log_in_degree,
            out_neighbor_strength,
            in_neighbor_strength,
        ]
    ).T.astype(np.float32)

    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True) + 1e-6
    return (features - mean) / std


def load_vnc_data(
    male_graph_path: str,
    female_graph_path: str,
    benchmark_mapping_path: str,
) -> VNCData:
    male_ids, female_ids, pairs = _read_mapping(benchmark_mapping_path)
    female_ids_unique = _unique_in_order(female_ids)

    n_nodes = len(male_ids)
    if len(female_ids_unique) != n_nodes:
        raise ValueError("Benchmark mapping does not form a full 1:1 mapping")

    male_to_idx = {node_id: idx for idx, node_id in enumerate(male_ids)}
    female_to_idx = {node_id: idx for idx, node_id in enumerate(female_ids_unique)}

    benchmark_perm = np.empty(n_nodes, dtype=np.int32)
    for male_id, female_id in pairs:
        benchmark_perm[male_to_idx[male_id]] = female_to_idx[female_id]

    male_src, male_dst, male_w = _read_graph(male_graph_path, male_to_idx, male_to_idx)
    female_src, female_dst, female_w = _read_graph(female_graph_path, female_to_idx, female_to_idx)

    female_keys = female_src.astype(np.int64) * n_nodes + female_dst.astype(np.int64)
    order = np.argsort(female_keys)

    male_features = _build_features(male_src, male_dst, male_w, n_nodes)
    female_features = _build_features(female_src, female_dst, female_w, n_nodes)

    return VNCData(
        male_ids=male_ids,
        female_ids=female_ids_unique,
        male_to_idx=male_to_idx,
        female_to_idx=female_to_idx,
        benchmark_perm=benchmark_perm,
        male_src=male_src,
        male_dst=male_dst,
        male_w=male_w,
        female_keys=female_keys[order],
        female_w_sorted=female_w[order],
        male_features=male_features,
        female_features=female_features,
    )


def score_alignment(data: VNCData, perm: np.ndarray) -> int:
    n_nodes = data.n_nodes
    mapped_keys = perm[data.male_src].astype(np.int64) * n_nodes + perm[data.male_dst].astype(np.int64)

    lookup_idx = np.searchsorted(data.female_keys, mapped_keys)
    in_bounds = lookup_idx < len(data.female_keys)
    lookup_idx_in = lookup_idx[in_bounds]

    edge_w = np.zeros(len(data.male_w), dtype=np.int32)
    exact_match = data.female_keys[lookup_idx_in] == mapped_keys[in_bounds]
    if np.any(exact_match):
        positions = np.nonzero(in_bounds)[0][exact_match]
        edge_w[positions] = data.female_w_sorted[lookup_idx_in[exact_match]]

    return int(np.minimum(data.male_w, edge_w).sum())


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(values), dtype=order.dtype)
    return rank


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(weights))
    if norm < 1e-8:
        return np.ones_like(weights) / np.sqrt(len(weights))
    return weights / norm


def build_perm_from_genome(data: VNCData, genome: VNCGenome) -> np.ndarray:
    weights = _normalize_weights(genome.weights)
    male_sig = data.male_features @ weights
    female_sig = data.female_features @ weights

    male_rank = _rank(male_sig)
    female_rank = _rank(female_sig)

    male_order = np.argsort(male_sig)
    female_order = np.argsort(female_sig)

    target_perm = np.empty(data.n_nodes, dtype=np.int32)
    target_perm[male_order] = female_order

    perm = np.copy(data.benchmark_perm)
    inverse_perm = np.empty(data.n_nodes, dtype=np.int32)
    inverse_perm[perm] = np.arange(data.n_nodes, dtype=np.int32)

    # Prioritize nodes where benchmark mapping and feature-rank mapping disagree most.
    rank_gap = np.abs(female_rank[perm] - male_rank).astype(np.float32)
    signature_gap = np.abs(male_sig - female_sig[perm])
    priority = rank_gap + genome.mutation_scale * signature_gap

    candidates = np.argsort(priority)[::-1]
    swaps_done = 0
    for male_idx in candidates:
        if swaps_done >= genome.swap_budget:
            break

        desired_female_idx = int(target_perm[male_idx])
        current_owner = int(inverse_perm[desired_female_idx])
        if current_owner == male_idx:
            continue

        current_female_idx = int(perm[male_idx])
        perm[male_idx] = desired_female_idx
        perm[current_owner] = current_female_idx
        inverse_perm[desired_female_idx] = male_idx
        inverse_perm[current_female_idx] = current_owner
        swaps_done += 1

    return perm


class LLMGuidedMutator:
    """Use a small language model to propose mutation directions for VNC genomes."""

    def __init__(self, model_name: str, seed: int) -> None:
        self.model_name = model_name
        self.seed = seed
        self._generator: Any | None = None

    def _generator_fn(self) -> Any:
        if self._generator is None:
            try:
                from transformers import pipeline, set_seed
            except Exception as exc:  # pragma: no cover - runtime dependency check
                raise RuntimeError(
                    "transformers is required for LLM-guided evolution. "
                    "Install with: pip install -e '.[llm]'"
                ) from exc

            set_seed(self.seed)
            self._generator = pipeline(
                task="text-generation",
                model=self.model_name,
            )
        return self._generator

    def _prompt(self, parent: VNCGenome, score: int, best_score: int, dim: int) -> str:
        weights_str = ", ".join(f"{w:.4f}" for w in parent.weights)
        return (
            "You are guiding evolutionary optimization for a graph matching challenge. "
            "Propose mutation signals for the next genome. "
            f"Parent score: {score}. Best score: {best_score}. "
            f"Parent swap_budget: {parent.swap_budget}. Parent mutation_scale: {parent.mutation_scale:.4f}. "
            f"Parent weights: [{weights_str}]. "
            f"Return exactly {dim + 2} real numbers on one line: "
            "<d1> <d2> ... <dN> <delta_swap_budget> <delta_mutation_scale>."
        )

    def propose(self, parent: VNCGenome, score: int, best_score: int) -> tuple[np.ndarray, int, float, str]:
        dim = int(parent.weights.shape[0])
        prompt = self._prompt(parent, score, best_score, dim)
        generator = self._generator_fn()

        generated = generator(
            prompt,
            max_new_tokens=64,
            do_sample=True,
            temperature=0.9,
            top_p=0.95,
            num_return_sequences=1,
        )[0]["generated_text"]

        tail = generated[len(prompt):]
        found = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", tail)
        if len(found) < dim + 2:
            byte_values = tail.encode("utf-8")
            if not byte_values:
                byte_values = b"fallback"
            repeats = (dim + 2 + len(byte_values) - 1) // len(byte_values)
            expanded = (byte_values * repeats)[: dim + 2]
            numbers = np.array(list(expanded), dtype=np.float32)
            numbers = (numbers / 127.5) - 1.0
        else:
            numbers = np.array([float(token) for token in found[: dim + 2]], dtype=np.float32)

        deltas = np.clip(numbers[:dim], -2.5, 2.5)
        delta_swap = int(np.clip(round(numbers[dim]), -120, 120))
        delta_scale = float(np.clip(numbers[dim + 1] * 0.05, -0.35, 0.35))
        return deltas, delta_swap, delta_scale, tail.strip()


def random_genome(rng: np.random.Generator, dim: int) -> VNCGenome:
    weights = rng.normal(size=dim).astype(np.float32)
    weights = _normalize_weights(weights)
    return VNCGenome(
        weights=weights,
        swap_budget=int(rng.integers(10, 220)),
        mutation_scale=float(rng.uniform(0.15, 1.4)),
    )


def crossover(parent_a: VNCGenome, parent_b: VNCGenome, rng: np.random.Generator) -> VNCGenome:
    alpha = float(rng.uniform(0.15, 0.85))
    child_weights = alpha * parent_a.weights + (1.0 - alpha) * parent_b.weights
    child_swap_budget = int(round(alpha * parent_a.swap_budget + (1.0 - alpha) * parent_b.swap_budget))
    child_mut_scale = float(alpha * parent_a.mutation_scale + (1.0 - alpha) * parent_b.mutation_scale)
    return VNCGenome(
        weights=_normalize_weights(child_weights),
        swap_budget=int(np.clip(child_swap_budget, 0, 400)),
        mutation_scale=float(np.clip(child_mut_scale, 0.01, 3.0)),
    )


def llm_mutate(
    parent: VNCGenome,
    parent_score: int,
    best_score: int,
    mutator: LLMGuidedMutator,
) -> tuple[VNCGenome, dict[str, Any]]:
    deltas, delta_swap, delta_scale, raw_text = mutator.propose(parent, parent_score, best_score)

    child_weights = _normalize_weights(parent.weights + parent.mutation_scale * deltas)
    child_swap_budget = int(np.clip(parent.swap_budget + delta_swap, 0, 400))
    child_mutation_scale = float(np.clip(parent.mutation_scale + delta_scale, 0.01, 3.0))

    child = VNCGenome(
        weights=child_weights,
        swap_budget=child_swap_budget,
        mutation_scale=child_mutation_scale,
    )
    mutation_note = {
        "delta_swap_budget": delta_swap,
        "delta_mutation_scale": delta_scale,
        "llm_excerpt": raw_text[:300],
    }
    return child, mutation_note


def evolve_vnc(
    data: VNCData,
    cfg: VNCEvolutionConfig,
    llm_mutator: LLMGuidedMutator,
) -> dict[str, Any]:
    rng = np.random.default_rng(cfg.seed)
    dim = int(data.male_features.shape[1])

    population = [random_genome(rng, dim) for _ in range(cfg.population_size)]

    best_score = score_alignment(data, data.benchmark_perm)
    best_perm = np.copy(data.benchmark_perm)
    best_genome = VNCGenome(
        weights=np.ones(dim, dtype=np.float32) / np.sqrt(dim),
        swap_budget=0,
        mutation_scale=0.0,
    )

    history: list[dict[str, Any]] = []

    for generation in range(cfg.generations):
        scored: list[tuple[VNCGenome, int, np.ndarray]] = []
        for genome in population:
            perm = build_perm_from_genome(data, genome)
            score = score_alignment(data, perm)
            scored.append((genome, score, perm))

            if score > best_score:
                best_score = score
                best_perm = np.copy(perm)
                best_genome = genome

        scored.sort(key=lambda row: row[1], reverse=True)
        elites = scored[: cfg.elite_size]
        generation_best = elites[0]
        history.append(
            {
                "generation": generation,
                "best_score": int(generation_best[1]),
                "best_genome": {
                    "weights": generation_best[0].weights.tolist(),
                    "swap_budget": generation_best[0].swap_budget,
                    "mutation_scale": generation_best[0].mutation_scale,
                },
            }
        )

        next_population: list[VNCGenome] = [row[0] for row in elites]
        while len(next_population) < cfg.population_size:
            idx = rng.choice(len(elites), size=2, replace=True)
            parent_a = elites[int(idx[0])]
            parent_b = elites[int(idx[1])]
            child = crossover(parent_a[0], parent_b[0], rng)
            child, _ = llm_mutate(child, parent_a[1], best_score, llm_mutator)
            next_population.append(child)

        population = next_population

    return {
        "config": asdict(cfg),
        "benchmark_score": int(score_alignment(data, data.benchmark_perm)),
        "best_score": int(best_score),
        "best_genome": {
            "weights": best_genome.weights.tolist(),
            "swap_budget": best_genome.swap_budget,
            "mutation_scale": best_genome.mutation_scale,
        },
        "history": history,
        "best_perm": best_perm.tolist(),
    }


def save_submission_csv_gz(
    data: VNCData,
    perm: np.ndarray,
    output_path: str,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(path, "wt") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Male Node ID", "Female Node ID"])
        for male_idx, female_idx in enumerate(perm.tolist()):
            writer.writerow([data.male_ids[male_idx], data.female_ids[int(female_idx)]])

    return path


def save_evolution_report(report: dict[str, Any], output_path: str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    return path


def fetch_leaderboard_top(challenge_url: str) -> LeaderboardTop:
    with urlopen(challenge_url) as response:  # nosec B310 - fixed URL in CLI
        html = response.read().decode("utf-8", errors="replace")

    rows = re.findall(
        r"<tr>\s*<td[^>]*>([^<]+)</td>\s*<td>(.*?)</td>\s*<td>([0-9,]+)</td>",
        html,
        flags=re.DOTALL,
    )
    if not rows:
        raise RuntimeError("Could not parse leaderboard rows from challenge page")

    first = rows[0]
    clean_name = re.sub(r"<[^>]+>", "", first[1]).strip()
    return LeaderboardTop(
        submitted_date=first[0].strip(),
        name=clean_name,
        score=int(first[2].replace(",", "")),
    )
