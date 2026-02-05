from ml_frontier_lab.experiments.run_lab import run_experiment


def test_smoke_experiment_runs() -> None:
    payload = run_experiment(
        generations=1,
        population=3,
        elite_size=1,
        seed=11,
        quick=True,
    )
    best_score = payload["results"]["best"]["best_score"]
    assert 0.0 <= best_score <= 1.0
