from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
import torch


@dataclass
class GraphTask:
    """Node-classification task with support/query episodic splits."""

    x: torch.Tensor
    a_hat: torch.Tensor
    y: torch.Tensor
    support_idx: torch.Tensor
    query_idx: torch.Tensor


@dataclass
class TaskDistribution:
    """Distribution over synthetic graph tasks."""

    n_nodes: int = 96
    n_features: int = 16
    n_classes: int = 3
    support_per_class: int = 4
    query_per_class: int = 12
    p_in_range: tuple[float, float] = (0.18, 0.45)
    p_out_range: tuple[float, float] = (0.01, 0.12)
    class_sep_range: tuple[float, float] = (1.2, 2.8)

    def sample(self, rng: np.random.Generator) -> GraphTask:
        p_in = rng.uniform(*self.p_in_range)
        p_out = rng.uniform(*self.p_out_range)
        if p_out >= p_in:
            p_out = max(0.001, p_in * 0.55)
        class_sep = rng.uniform(*self.class_sep_range)
        seed = int(rng.integers(0, 10_000_000))
        return build_sbm_task(
            n_nodes=self.n_nodes,
            n_features=self.n_features,
            n_classes=self.n_classes,
            support_per_class=self.support_per_class,
            query_per_class=self.query_per_class,
            p_in=p_in,
            p_out=p_out,
            class_sep=class_sep,
            seed=seed,
        )


def _normalized_adjacency(adj: np.ndarray) -> np.ndarray:
    adj = adj + np.eye(adj.shape[0], dtype=np.float32)
    deg = np.sum(adj, axis=1)
    inv_sqrt_deg = np.zeros_like(deg, dtype=np.float32)
    np.power(deg, -0.5, where=deg > 0, out=inv_sqrt_deg)
    d_mat = np.diag(inv_sqrt_deg)
    return d_mat @ adj @ d_mat


def _episodic_indices(
    labels: np.ndarray,
    n_classes: int,
    support_per_class: int,
    query_per_class: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    support_idx: list[int] = []
    query_idx: list[int] = []

    for c in range(n_classes):
        class_indices = np.where(labels == c)[0]
        rng.shuffle(class_indices)
        needed = support_per_class + query_per_class
        if len(class_indices) < needed:
            repeats = math.ceil(needed / max(1, len(class_indices)))
            class_indices = np.tile(class_indices, repeats)
        support_idx.extend(class_indices[:support_per_class].tolist())
        query_idx.extend(class_indices[support_per_class:needed].tolist())

    return np.array(support_idx), np.array(query_idx)


def build_sbm_task(
    n_nodes: int,
    n_features: int,
    n_classes: int,
    support_per_class: int,
    query_per_class: int,
    p_in: float,
    p_out: float,
    class_sep: float,
    seed: int,
) -> GraphTask:
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(n_classes), math.ceil(n_nodes / n_classes))[:n_nodes]
    rng.shuffle(labels)

    centers = rng.normal(loc=0.0, scale=class_sep, size=(n_classes, n_features))
    x = centers[labels] + rng.normal(loc=0.0, scale=1.0, size=(n_nodes, n_features))

    same_class = labels[:, None] == labels[None, :]
    edge_probs = np.where(same_class, p_in, p_out)
    random_matrix = rng.uniform(size=(n_nodes, n_nodes))
    upper = np.triu(random_matrix < edge_probs, k=1)
    adj = upper + upper.T

    support_idx, query_idx = _episodic_indices(
        labels,
        n_classes,
        support_per_class,
        query_per_class,
        rng,
    )
    a_hat = _normalized_adjacency(adj.astype(np.float32))

    return GraphTask(
        x=torch.tensor(x, dtype=torch.float32),
        a_hat=torch.tensor(a_hat, dtype=torch.float32),
        y=torch.tensor(labels, dtype=torch.long),
        support_idx=torch.tensor(support_idx, dtype=torch.long),
        query_idx=torch.tensor(query_idx, dtype=torch.long),
    )


def sample_tasks(distribution: TaskDistribution, seeds: Iterable[int]) -> list[GraphTask]:
    tasks: list[GraphTask] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        tasks.append(distribution.sample(rng))
    return tasks
