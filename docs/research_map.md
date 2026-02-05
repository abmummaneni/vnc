# Research Map: Evolution x Graph Learning x Meta-Learning

## 1) Sakana-style evolution as a search controller

Use evolution to search over learning rules, not only model weights.
In this repo, each genome defines:
- graph model capacity (`hidden_dim`, `num_layers`, `dropout`)
- adaptation behavior (`inner_steps`, `inner_lr`)
- meta update behavior (`meta_steps`, `meta_lr`, `weight_decay`)

This follows the spirit of open-ended automated discovery: keep a population, score, select, recombine, mutate.

## 2) Graph learning as the environment

Graph tasks are generated from stochastic block models with varying:
- intra-community edge probability
- inter-community edge probability
- class separation in feature space

This creates a controlled distribution shift. A strong genome should adapt quickly across these shifts.

## 3) Meta-learning as the fitness objective

Fitness is not plain train accuracy. Fitness is few-shot query accuracy after adaptation.
That objective encourages:
- fast adaptation
- robust representations
- transfer across related graph tasks

## 4) Concrete links to explore

1. Evolving message-passing depth
Evaluate whether populations converge to shallow or deep propagation when graph homophily changes.

2. Evolving adaptation budgets
Test if high-performing genomes prefer more inner steps or better initializations.

3. Diversity-aware evolution
Add novelty score (for example, cosine distance in hyperparameter space) to avoid premature convergence.

4. Task-conditioned mutation
Change mutation scale based on recent graph regimes. If p-in/p-out gap shrinks, increase exploration.

5. Graph structure-aware genomes
Encode structural priors in genomes, for example regularization tied to graph density.

## 5) Next upgrade path

1. Replace dense GCN with PyG operators.
2. Replace synthetic SBM with a real benchmark (Cora, CiteSeer, ogbn-arxiv).
3. Add multi-objective selection: accuracy, adaptation speed, and model size.
4. Add population memory and lineage analysis.
