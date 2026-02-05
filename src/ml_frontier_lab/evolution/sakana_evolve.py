from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_frontier_lab.data.sbm_tasks import TaskDistribution
from ml_frontier_lab.meta.reptile import ReptileConfig, evaluate_meta_model, train_reptile
from ml_frontier_lab.models.simple_gcn import SimpleGCN


@dataclass
class Genome:
    hidden_dim: int
    num_layers: int
    dropout: float
    inner_steps: int
    meta_steps: int
    inner_lr: float
    meta_lr: float
    weight_decay: float


@dataclass
class EvolutionConfig:
    population_size: int = 8
    generations: int = 4
    elite_size: int = 3
    mutation_rate: float = 0.45
    eval_tasks: int = 10
    seed: int = 7


def random_genome(rng: np.random.Generator) -> Genome:
    return Genome(
        hidden_dim=int(rng.choice([16, 24, 32, 48, 64])),
        num_layers=int(rng.choice([1, 2, 3])),
        dropout=float(rng.uniform(0.0, 0.5)),
        inner_steps=int(rng.choice([2, 3, 4, 5, 6])),
        meta_steps=int(rng.choice([12, 18, 25, 35])),
        inner_lr=float(10 ** rng.uniform(-2.0, -0.7)),
        meta_lr=float(10 ** rng.uniform(-1.2, -0.2)),
        weight_decay=float(10 ** rng.uniform(-6.0, -3.0)),
    )


def mutate(genome: Genome, rng: np.random.Generator) -> Genome:
    candidate = Genome(**asdict(genome))
    fields = list(asdict(candidate).keys())
    n_mutations = 1 + int(rng.random() < 0.35)

    for field_name in rng.choice(fields, size=n_mutations, replace=False):
        if field_name == "hidden_dim":
            candidate.hidden_dim = int(rng.choice([16, 24, 32, 48, 64]))
        elif field_name == "num_layers":
            candidate.num_layers = int(rng.choice([1, 2, 3]))
        elif field_name == "dropout":
            candidate.dropout = float(np.clip(candidate.dropout + rng.normal(0, 0.1), 0.0, 0.65))
        elif field_name == "inner_steps":
            candidate.inner_steps = int(np.clip(candidate.inner_steps + rng.choice([-1, 1]), 1, 8))
        elif field_name == "meta_steps":
            candidate.meta_steps = int(np.clip(candidate.meta_steps + rng.choice([-4, 4]), 8, 50))
        elif field_name == "inner_lr":
            candidate.inner_lr = float(np.clip(candidate.inner_lr * 10 ** rng.normal(0, 0.15), 1e-3, 0.4))
        elif field_name == "meta_lr":
            candidate.meta_lr = float(np.clip(candidate.meta_lr * 10 ** rng.normal(0, 0.12), 0.02, 0.9))
        elif field_name == "weight_decay":
            candidate.weight_decay = float(
                np.clip(candidate.weight_decay * 10 ** rng.normal(0, 0.4), 1e-7, 1e-2)
            )
    return candidate


def crossover(parent_a: Genome, parent_b: Genome, rng: np.random.Generator) -> Genome:
    data_a = asdict(parent_a)
    data_b = asdict(parent_b)
    child = {
        key: data_a[key] if rng.random() < 0.5 else data_b[key]
        for key in data_a
    }
    return Genome(**child)


def evaluate_genome(
    genome: Genome,
    distribution: TaskDistribution,
    rng: np.random.Generator,
) -> float:
    model = SimpleGCN(
        in_features=distribution.n_features,
        hidden_dim=genome.hidden_dim,
        num_classes=distribution.n_classes,
        num_layers=genome.num_layers,
        dropout=genome.dropout,
    )
    reptile_cfg = ReptileConfig(
        meta_steps=genome.meta_steps,
        tasks_per_step=3,
        inner_steps=genome.inner_steps,
        inner_lr=genome.inner_lr,
        meta_lr=genome.meta_lr,
        weight_decay=genome.weight_decay,
    )
    train_reptile(model, distribution, reptile_cfg, rng)
    return evaluate_meta_model(
        model,
        distribution,
        rng,
        n_tasks=12,
        inner_steps=genome.inner_steps,
        inner_lr=genome.inner_lr,
        weight_decay=genome.weight_decay,
    )


def evolve(
    distribution: TaskDistribution,
    cfg: EvolutionConfig,
) -> dict[str, Any]:
    rng = np.random.default_rng(cfg.seed)
    population = [random_genome(rng) for _ in range(cfg.population_size)]

    leaderboard: list[dict[str, Any]] = []

    for generation in range(cfg.generations):
        scored: list[tuple[Genome, float]] = []
        for genome in population:
            score = evaluate_genome(genome, distribution, rng)
            scored.append((genome, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        elites = scored[: cfg.elite_size]
        best_genome, best_score = elites[0]
        leaderboard.append(
            {
                "generation": generation,
                "best_score": float(best_score),
                "best_genome": asdict(best_genome),
            }
        )

        next_population: list[Genome] = [genome for genome, _ in elites]
        while len(next_population) < cfg.population_size:
            parent_indices = rng.choice(len(elites), size=2, replace=True)
            parent_a = elites[int(parent_indices[0])][0]
            parent_b = elites[int(parent_indices[1])][0]
            child = crossover(parent_a, parent_b, rng)
            if rng.random() < cfg.mutation_rate:
                child = mutate(child, rng)
            next_population.append(child)
        population = next_population

    final_best = max(leaderboard, key=lambda row: row["best_score"])
    return {
        "config": asdict(cfg),
        "history": leaderboard,
        "best": final_best,
    }


def save_results(results: dict[str, Any], output_dir: str = "outputs") -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    out_file = path / "evolution_results.json"
    out_file.write_text(json.dumps(results, indent=2))
    return out_file
