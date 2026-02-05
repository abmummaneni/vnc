# ML Frontier Lab

A collaborative playground for two people to explore:
- Sakana-inspired evolutionary search
- Graph learning on synthetic tasks
- Meta-learning with fast adaptation (Reptile baseline)

This repo is intentionally small so you can iterate quickly in Codex.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m ml_frontier_lab.experiments.run_lab --mode smoke
```

Outputs are written to `outputs/evolution_results.json`.

## VNC Challenge (LLM-guided evolution)

To apply an AlphaEvolve/SakanaEvolve style loop to FlyWire VNC matching with an explicit language-model mutation step:

```bash
pip install -e ".[dev,llm]"
python -m ml_frontier_lab.experiments.run_vnc_challenge \
  --generations 6 \
  --population 8 \
  --elite-size 3 \
  --llm-model sshleifer/tiny-gpt2
```

Outputs:
- `outputs/vnc_llm_evolution_report.json`
- `outputs/vnc_llm_submission.csv.gz`

## VNC Challenge (DSL AST Code Evolution)

This mode evolves executable DSL programs (algorithm code substrate), not only scalar hyperparameters.

```bash
pip install -e ".[dev,llm]"
python -m ml_frontier_lab.experiments.run_vnc_dsl_evolve \
  --llm-provider openai \
  --openai-model gpt-4.1 \
  --population 64 \
  --generations 20 \
  --seeds 11,23,37 \
  --output-dir outputs/vnc_dsl_campaign
```

Main artifacts:
- `outputs/vnc_dsl_campaign/program_archive.jsonl`
- `outputs/vnc_dsl_campaign/lineage.jsonl`
- `outputs/vnc_dsl_campaign/top_programs/`
- `outputs/vnc_dsl_campaign/best_submission.csv.gz`
- `outputs/vnc_dsl_campaign/campaign_report.json`

## Why this project

You can treat each genome as a candidate learning strategy, mutate it, and evaluate how well it adapts to new graph tasks.
That gives you one shared testbed to compare:
- evolution-driven discovery (Sakana-style idea)
- graph inductive bias (GCN)
- meta-learning adaptation (Reptile)

## Project structure

- `src/ml_frontier_lab/data/sbm_tasks.py`: synthetic graph-task generator
- `src/ml_frontier_lab/models/simple_gcn.py`: simple dense GCN
- `src/ml_frontier_lab/meta/reptile.py`: meta-learning inner/outer loops
- `src/ml_frontier_lab/evolution/sakana_evolve.py`: population search and mutation
- `src/ml_frontier_lab/experiments/run_lab.py`: CLI experiment runner
- `docs/research_map.md`: concrete ways to relate evolution, graph learning, and meta-learning
- `docs/collaboration.md`: Codex + git workflow for two collaborators

## Suggested first experiments

1. Run smoke mode and commit results.
2. Increase `--generations` and `--population`.
3. Compare high vs low `inner_steps` to measure adaptation speed.
4. Change graph task ranges in `TaskDistribution` and watch which genomes survive.

## Collaboration loop

1. Create a branch per idea, for example `codex/evo-mut-rate`.
2. Run one experiment and keep changes focused.
3. Open a PR with the result JSON and short notes.
4. Merge, then start the next experiment from `main`.

## References

- ShinkaEvolve (Sakana AI + collaborators): [arXiv:2506.10943](https://arxiv.org/abs/2506.10943)
- GCN (Kipf & Welling): [arXiv:1609.02907](https://arxiv.org/abs/1609.02907)
- MAML (Finn et al.): [arXiv:1703.03400](https://arxiv.org/abs/1703.03400)
- Reptile (Nichol et al.): [arXiv:1803.02999](https://arxiv.org/abs/1803.02999)
- Meta-GNN (few-shot node classification): [arXiv:1905.09718](https://arxiv.org/abs/1905.09718)
