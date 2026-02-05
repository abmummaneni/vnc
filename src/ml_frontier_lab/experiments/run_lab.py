from __future__ import annotations

import argparse
from dataclasses import asdict

from ml_frontier_lab.data.sbm_tasks import TaskDistribution
from ml_frontier_lab.evolution.sakana_evolve import EvolutionConfig, evolve, save_results


def run_experiment(
    generations: int,
    population: int,
    elite_size: int,
    seed: int,
    quick: bool,
) -> dict:
    distribution = TaskDistribution(
        n_nodes=72 if quick else 96,
        n_features=14,
        n_classes=3,
        support_per_class=4,
        query_per_class=10 if quick else 12,
    )
    cfg = EvolutionConfig(
        population_size=population,
        generations=generations,
        elite_size=elite_size,
        mutation_rate=0.5,
        eval_tasks=8 if quick else 12,
        seed=seed,
    )
    results = evolve(distribution, cfg)
    return {
        "distribution": asdict(distribution),
        "results": results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a Sakana-inspired evolution + graph/meta-learning experiment"
    )
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--population", type=int, default=5)
    parser.add_argument("--elite-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke",
        help="smoke is fast and useful for collaboration setup",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    quick = args.mode == "smoke"
    payload = run_experiment(
        generations=args.generations,
        population=args.population,
        elite_size=args.elite_size,
        seed=args.seed,
        quick=quick,
    )
    output_path = save_results(payload["results"])

    best = payload["results"]["best"]
    print("Saved results:", output_path)
    print("Best generation:", best["generation"])
    print("Best score:", round(best["best_score"], 4))
    print("Best genome:")
    for key, value in best["best_genome"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
