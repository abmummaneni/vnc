from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml_frontier_lab.challenges.vnc_evolve_code import DSLCampaignConfig, run_dsl_evolution_campaign
from ml_frontier_lab.challenges.vnc_llm_codegen import (
    DeterministicFallbackCodegen,
    OpenAICodegenProvider,
)
from ml_frontier_lab.challenges.vnc_matching import (
    fetch_leaderboard_top,
    load_vnc_data,
    save_submission_csv_gz,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DSL-AST code evolution for the FlyWire VNC matching challenge"
    )
    parser.add_argument("--male-graph", default="data/vnc/male_connectome_graph.csv.gz")
    parser.add_argument("--female-graph", default="data/vnc/female_connectome_graph.csv.gz")
    parser.add_argument("--benchmark-mapping", default="data/vnc/vnc_matching_submission_benchmark_5154247.csv.gz")

    parser.add_argument("--llm-provider", choices=["openai", "fallback"], default="openai")
    parser.add_argument("--openai-model", default="gpt-4.1")

    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--elite-keep", type=int, default=8)
    parser.add_argument("--novelty-keep", type=int, default=4)
    parser.add_argument("--stagnation-window", type=int, default=5)
    parser.add_argument("--seeds", default="11,23,37")
    parser.add_argument("--topk-finalists", type=int, default=50)
    parser.add_argument("--approx-filter-ratio", type=float, default=0.35)

    parser.add_argument("--output-dir", default="outputs/vnc_dsl_campaign")
    parser.add_argument("--leaderboard-url", default="https://codex.flywire.ai/app/vnc_matching_challenge")
    return parser.parse_args()


def _parse_seeds(raw: str) -> list[int]:
    out: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(int(token))
    if not out:
        out = [11]
    return out


def main() -> None:
    args = parse_args()

    data = load_vnc_data(
        male_graph_path=args.male_graph,
        female_graph_path=args.female_graph,
        benchmark_mapping_path=args.benchmark_mapping,
    )

    seeds = _parse_seeds(args.seeds)
    cfg = DSLCampaignConfig(
        generations=args.generations,
        population_size=args.population,
        elite_keep=args.elite_keep,
        novelty_keep=args.novelty_keep,
        stagnation_window=args.stagnation_window,
        seeds=seeds,
        approx_filter_ratio=args.approx_filter_ratio,
        topk_finalists=args.topk_finalists,
    )

    if args.llm_provider == "openai":
        provider = OpenAICodegenProvider(model=args.openai_model, seed=seeds[0])
    else:
        provider = DeterministicFallbackCodegen(seed=seeds[0])

    results = run_dsl_evolution_campaign(
        data=data,
        cfg=cfg,
        llm_provider=provider,
        output_dir=args.output_dir,
    )

    best = results["best_candidate"]
    submission_path = save_submission_csv_gz(
        data=data,
        perm=np.asarray(best.perm, dtype=np.int32),
        output_path=str(Path(args.output_dir) / "best_submission.csv.gz"),
    )

    top = None
    gap = None
    pct = None
    try:
        top = fetch_leaderboard_top(args.leaderboard_url)
        gap = int(top.score - int(best.score))
        pct = round((100.0 * best.score) / max(1, top.score), 2)
    except Exception:
        pass

    summary = {
        "leaderboard_top": (
            {
                "name": top.name,
                "submitted_date": top.submitted_date,
                "score": top.score,
            }
            if top is not None
            else None
        ),
        "best_score": int(best.score),
        "gap_to_top": gap,
        "percent_of_top": pct,
        "submission_path": str(submission_path),
        "campaign_report_path": results["campaign_report_path"],
        "program_archive_path": results["program_archive_path"],
        "lineage_path": results["lineage_path"],
        "top_programs_dir": results["top_programs_dir"],
        "best_program": best.program.to_dict(),
    }
    summary_path = Path(args.output_dir) / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("Summary:", summary_path)
    print("Submission:", submission_path)
    if top is not None:
        print("Leaderboard top:", top.score, "(", top.name, ")")
        print("Gap to top:", gap)
    else:
        print("Leaderboard top: unavailable (offline or parse failure)")
    print("Best score:", best.score)


if __name__ == "__main__":
    main()
