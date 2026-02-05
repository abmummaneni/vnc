from __future__ import annotations

import argparse
import time

import numpy as np

from ml_frontier_lab.challenges.vnc_matching import (
    LLMGuidedMutator,
    VNCEvolutionConfig,
    evolve_vnc,
    fetch_leaderboard_top,
    save_evolution_report,
    save_submission_csv_gz,
    load_vnc_data,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run LLM-guided evolutionary search for the FlyWire VNC matching challenge"
        )
    )
    parser.add_argument(
        "--male-graph",
        default="data/vnc/male_connectome_graph.csv.gz",
        help="Path to male connectome graph CSV.GZ",
    )
    parser.add_argument(
        "--female-graph",
        default="data/vnc/female_connectome_graph.csv.gz",
        help="Path to female connectome graph CSV.GZ",
    )
    parser.add_argument(
        "--benchmark-mapping",
        default="data/vnc/vnc_matching_submission_benchmark_5154247.csv.gz",
        help="Path to benchmark mapping CSV.GZ",
    )
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--elite-size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--llm-model",
        default="sshleifer/tiny-gpt2",
        help="HuggingFace text-generation model used for mutation proposals",
    )
    parser.add_argument(
        "--leaderboard-url",
        default="https://codex.flywire.ai/app/vnc_matching_challenge",
        help="Challenge page URL used to parse current leaderboard top score",
    )
    parser.add_argument(
        "--report-out",
        default="outputs/vnc_llm_evolution_report.json",
        help="Path for JSON report",
    )
    parser.add_argument(
        "--submission-out",
        default="outputs/vnc_llm_submission.csv.gz",
        help="Path for generated CSV.GZ submission",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()

    data = load_vnc_data(
        male_graph_path=args.male_graph,
        female_graph_path=args.female_graph,
        benchmark_mapping_path=args.benchmark_mapping,
    )

    cfg = VNCEvolutionConfig(
        generations=args.generations,
        population_size=args.population,
        elite_size=args.elite_size,
        seed=args.seed,
    )

    mutator = LLMGuidedMutator(model_name=args.llm_model, seed=args.seed)
    results = evolve_vnc(data, cfg, mutator)

    best_perm = np.asarray(results["best_perm"], dtype=np.int32)
    submission_path = save_submission_csv_gz(data, best_perm, args.submission_out)

    top = fetch_leaderboard_top(args.leaderboard_url)

    gap = int(top.score - results["best_score"])
    pct_of_top = 100.0 * results["best_score"] / max(1, top.score)

    report = {
        "runtime_seconds": round(time.time() - t0, 2),
        "leaderboard_top": {
            "submitted_date": top.submitted_date,
            "name": top.name,
            "score": top.score,
        },
        "benchmark_score": results["benchmark_score"],
        "best_score": results["best_score"],
        "gap_to_top": gap,
        "percent_of_top": round(pct_of_top, 2),
        "config": results["config"],
        "history": results["history"],
        "submission_path": str(submission_path),
    }
    report_path = save_evolution_report(report, args.report_out)

    print("Report:", report_path)
    print("Submission:", submission_path)
    print("Top leaderboard score:", top.score, "(", top.name, ",", top.submitted_date, ")")
    print("Benchmark score:", results["benchmark_score"])
    print("LLM-evolution best score:", results["best_score"])
    print("Gap to top:", gap)
    print("Percent of top:", round(pct_of_top, 2))


if __name__ == "__main__":
    main()
