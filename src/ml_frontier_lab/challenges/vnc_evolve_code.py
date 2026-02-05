from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from ml_frontier_lab.challenges.vnc_dsl import (
    ProgramAST,
    default_safe_program,
    program_distance,
    program_to_dsl,
    random_program,
    validate_program,
)
from ml_frontier_lab.challenges.vnc_llm_codegen import (
    BaseCodegenProvider,
    apply_mutation_edits,
    recombine_programs,
)
from ml_frontier_lab.challenges.vnc_matching import VNCData, score_alignment
from ml_frontier_lab.challenges.vnc_program_executor import execute_program


@dataclass
class DSLCampaignConfig:
    generations: int = 20
    population_size: int = 64
    elite_keep: int = 8
    novelty_keep: int = 4
    stagnation_window: int = 5
    seeds: list[int] | None = None
    approx_filter_ratio: float = 0.35
    topk_finalists: int = 50


@dataclass
class Candidate:
    id: str
    program: ProgramAST
    perm: np.ndarray
    score: int
    runtime_seconds: float
    estimate_gain: float
    parent_ids: list[str]
    generation: int


@dataclass
class _DryCandidate:
    id: str
    program: ProgramAST
    perm: np.ndarray
    runtime_seconds: float
    estimate_gain: float
    generation: int


def _behavior_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a != b))


def _local_repair(
    data: VNCData,
    perm: np.ndarray,
    rng: np.random.Generator,
    passes: int,
) -> tuple[np.ndarray, int]:
    best_perm = np.copy(perm)
    best_score = score_alignment(data, best_perm)
    n = data.n_nodes

    for _ in range(max(0, passes)):
        # Small swap neighborhood around random anchors.
        for _ in range(32):
            i, j = rng.choice(n, size=2, replace=False)
            candidate = np.copy(best_perm)
            candidate[i], candidate[j] = candidate[j], candidate[i]
            s = score_alignment(data, candidate)
            if s > best_score:
                best_score = s
                best_perm = candidate

    return best_perm, best_score


def _score_key(c: Candidate) -> tuple[int, float, float]:
    return (c.score, -c.runtime_seconds, c.estimate_gain)


def _dry_run_program(
    data: VNCData,
    candidate_id: str,
    program: ProgramAST,
    generation: int,
    rng: np.random.Generator,
) -> _DryCandidate:
    run = execute_program(data, program, rng)
    return _DryCandidate(
        id=candidate_id,
        program=program,
        perm=run.perm,
        runtime_seconds=run.runtime_seconds,
        estimate_gain=run.estimate_gain,
        generation=generation,
    )


def _select_with_novelty(
    evaluated: list[Candidate],
    elite_keep: int,
    novelty_keep: int,
    benchmark_perm: np.ndarray,
) -> list[Candidate]:
    ranked = sorted(evaluated, key=_score_key, reverse=True)
    elites = ranked[:elite_keep]

    # Novelty scores against elites and benchmark behavior.
    novelty_pool = ranked[elite_keep:]
    novelty_scored: list[tuple[float, Candidate]] = []
    for cand in novelty_pool:
        if elites:
            ast_d = float(np.mean([program_distance(cand.program, e.program) for e in elites]))
        else:
            ast_d = 0.0
        beh_d = _behavior_distance(cand.perm, benchmark_perm)
        novelty = ast_d + beh_d
        novelty_scored.append((novelty, cand))

    novelty_scored.sort(key=lambda row: row[0], reverse=True)
    keep_novel = [c for _, c in novelty_scored[:novelty_keep]]

    out = elites + keep_novel
    seen: set[str] = set()
    unique: list[Candidate] = []
    for cand in out:
        if cand.id in seen:
            continue
        seen.add(cand.id)
        unique.append(cand)
    return unique


def _ensure_valid(program: ProgramAST) -> ProgramAST:
    if validate_program(program):
        return default_safe_program()
    return program


def _write_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def run_dsl_evolution_campaign(
    data: VNCData,
    cfg: DSLCampaignConfig,
    llm_provider: BaseCodegenProvider,
    output_dir: str,
) -> dict[str, Any]:
    seeds = cfg.seeds or [11]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / "program_archive.jsonl"
    lineage_path = out_dir / "lineage.jsonl"
    top_programs_dir = out_dir / "top_programs"
    top_programs_dir.mkdir(parents=True, exist_ok=True)

    if archive_path.exists():
        archive_path.unlink()
    if lineage_path.exists():
        lineage_path.unlink()

    global_best: Candidate | None = None
    per_seed_results: list[dict[str, Any]] = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        base_templates = [
            default_safe_program(),
            ProgramAST.from_dict(default_safe_program().to_dict()),
            random_program(seed + 101),
            random_program(seed + 202),
        ]
        base_templates[1].init_strategy.strategy = "signature_rank"
        base_templates[1].candidate_selector.strategy = "random"

        population: list[ProgramAST] = []
        for i in range(cfg.population_size):
            if i < len(base_templates):
                population.append(_ensure_valid(base_templates[i]))
            else:
                population.append(_ensure_valid(random_program(seed + i * 13)))

        best_for_seed: Candidate | None = None
        no_improve_generations = 0

        for generation in range(cfg.generations):
            dry_runs: list[_DryCandidate] = []
            for idx, program in enumerate(population):
                cid = f"seed{seed}_g{generation}_i{idx}"
                dry = _dry_run_program(
                    data=data,
                    candidate_id=cid,
                    program=program,
                    generation=generation,
                    rng=rng,
                )
                dry_runs.append(dry)

            # Approximate filter before exact scoring.
            dry_runs.sort(key=lambda c: c.estimate_gain, reverse=True)
            keep_n = int(max(cfg.elite_keep + cfg.novelty_keep, round(len(dry_runs) * cfg.approx_filter_ratio)))
            shortlist = dry_runs[:keep_n]

            evaluated: list[Candidate] = []
            for dry in shortlist:
                score = score_alignment(data, dry.perm)
                cand = Candidate(
                    id=dry.id,
                    program=dry.program,
                    perm=dry.perm,
                    score=score,
                    runtime_seconds=dry.runtime_seconds,
                    estimate_gain=dry.estimate_gain,
                    parent_ids=[],
                    generation=dry.generation,
                )
                evaluated.append(cand)
                _write_jsonl(
                    archive_path,
                    {
                        "id": cand.id,
                        "seed": seed,
                        "generation": generation,
                        "score": score,
                        "runtime_seconds": round(cand.runtime_seconds, 6),
                        "estimate_gain": round(cand.estimate_gain, 6),
                        "program": cand.program.to_dict(),
                    },
                )

            survivors = _select_with_novelty(
                evaluated,
                elite_keep=cfg.elite_keep,
                novelty_keep=cfg.novelty_keep,
                benchmark_perm=data.benchmark_perm,
            )

            generation_best = max(evaluated, key=lambda c: c.score)
            if best_for_seed is None or generation_best.score > best_for_seed.score:
                best_for_seed = generation_best
                no_improve_generations = 0
            else:
                no_improve_generations += 1

            if global_best is None or generation_best.score > global_best.score:
                global_best = generation_best

            # Local repair for top few survivors.
            repaired_survivors: list[Candidate] = []
            for cand in survivors[: min(4, len(survivors))]:
                repaired_perm, repaired_score = _local_repair(
                    data,
                    cand.perm,
                    rng,
                    passes=int(cand.program.budget_policy.repair_passes),
                )
                if repaired_score > cand.score:
                    repaired = Candidate(
                        id=f"{cand.id}_repair",
                        program=cand.program,
                        perm=repaired_perm,
                        score=repaired_score,
                        runtime_seconds=cand.runtime_seconds,
                        estimate_gain=cand.estimate_gain,
                        parent_ids=[cand.id],
                        generation=generation,
                    )
                    repaired_survivors.append(repaired)
                    _write_jsonl(
                        lineage_path,
                        {
                            "parent_ids": [cand.id],
                            "child_id": repaired.id,
                            "seed": seed,
                            "generation": generation,
                            "event": "local_repair",
                        },
                    )

            survivors.extend(repaired_survivors)
            survivors = sorted(survivors, key=_score_key, reverse=True)[: max(2, cfg.elite_keep + cfg.novelty_keep)]

            # Reproduce next population with LLM-guided mutation and recombination.
            next_population: list[ProgramAST] = [ProgramAST.from_dict(c.program.to_dict()) for c in survivors]
            while len(next_population) < cfg.population_size:
                pidx = rng.choice(len(survivors), size=2, replace=True)
                pa = survivors[int(pidx[0])]
                pb = survivors[int(pidx[1])]

                child = recombine_programs(pa.program, pb.program)

                try:
                    edits = llm_provider.propose_mutations(
                        parent_program=child,
                        parent_score=pa.score,
                        best_score=best_for_seed.score if best_for_seed else pa.score,
                        attempts=3,
                    )
                except Exception:
                    # Deterministic fallback mutation path should live in provider,
                    # but this extra guard ensures campaign continuity.
                    edits = []

                child_mut = apply_mutation_edits(child, edits)
                child_mut = _ensure_valid(child_mut)

                next_population.append(child_mut)
                _write_jsonl(
                    lineage_path,
                    {
                        "parent_ids": [pa.id, pb.id],
                        "child_id": f"seed{seed}_g{generation+1}_i{len(next_population)-1}",
                        "seed": seed,
                        "generation": generation,
                        "event": "llm_recombine_mutate",
                        "edits": [e.__dict__ for e in edits],
                    },
                )

            population = next_population

            if no_improve_generations >= cfg.stagnation_window:
                # Inject diversity to escape local basin.
                for i in range(min(6, len(population))):
                    population[-1 - i] = _ensure_valid(random_program(seed + generation * 100 + i))
                no_improve_generations = 0

        assert best_for_seed is not None
        per_seed_results.append(
            {
                "seed": seed,
                "best_score": best_for_seed.score,
                "best_candidate_id": best_for_seed.id,
                "best_program": best_for_seed.program.to_dict(),
            }
        )

    assert global_best is not None

    # Persist top programs.
    with (out_dir / "campaign_report.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "generated_at": time.time(),
                "config": {
                    "generations": cfg.generations,
                    "population_size": cfg.population_size,
                    "elite_keep": cfg.elite_keep,
                    "novelty_keep": cfg.novelty_keep,
                    "stagnation_window": cfg.stagnation_window,
                    "seeds": seeds,
                },
                "benchmark_score": int(score_alignment(data, data.benchmark_perm)),
                "best_score": global_best.score,
                "best_candidate_id": global_best.id,
                "per_seed": per_seed_results,
                "artifacts": {
                    "program_archive": str(archive_path),
                    "lineage": str(lineage_path),
                    "top_programs_dir": str(top_programs_dir),
                },
            },
            handle,
            indent=2,
        )

    # Top programs from archive by exact score.
    rows: list[dict[str, Any]] = []
    with archive_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))

    rows.sort(key=lambda r: int(r["score"]), reverse=True)
    for rank, row in enumerate(rows[: max(1, cfg.topk_finalists)], start=1):
        program = ProgramAST.from_dict(row["program"])
        stem = f"rank_{rank:03d}_score_{int(row['score'])}_{row['id']}"
        (top_programs_dir / f"{stem}.json").write_text(json.dumps(row["program"], indent=2))
        (top_programs_dir / f"{stem}.dsl").write_text(program_to_dsl(program))

    return {
        "best_candidate": global_best,
        "campaign_report_path": str(out_dir / "campaign_report.json"),
        "program_archive_path": str(archive_path),
        "lineage_path": str(lineage_path),
        "top_programs_dir": str(top_programs_dir),
    }
