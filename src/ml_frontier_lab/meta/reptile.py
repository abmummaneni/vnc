from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ml_frontier_lab.data.sbm_tasks import GraphTask, TaskDistribution


@dataclass
class ReptileConfig:
    meta_steps: int = 25
    tasks_per_step: int = 3
    inner_steps: int = 5
    inner_lr: float = 0.05
    meta_lr: float = 0.12
    weight_decay: float = 1e-4


def _clone_model(model: nn.Module) -> nn.Module:
    return deepcopy(model)


def adapt_model(
    model: nn.Module,
    task: GraphTask,
    inner_steps: int,
    inner_lr: float,
    weight_decay: float,
) -> nn.Module:
    adapted = _clone_model(model)
    optimizer = torch.optim.SGD(adapted.parameters(), lr=inner_lr, weight_decay=weight_decay)

    for _ in range(inner_steps):
        logits = adapted(task.x, task.a_hat)
        loss = F.cross_entropy(logits[task.support_idx], task.y[task.support_idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return adapted


def query_accuracy(model: nn.Module, task: GraphTask) -> float:
    with torch.no_grad():
        logits = model(task.x, task.a_hat)
        pred = logits[task.query_idx].argmax(dim=-1)
        target = task.y[task.query_idx]
        return (pred == target).float().mean().item()


def evaluate_meta_model(
    model: nn.Module,
    distribution: TaskDistribution,
    rng: np.random.Generator,
    n_tasks: int,
    inner_steps: int,
    inner_lr: float,
    weight_decay: float,
) -> float:
    scores: list[float] = []
    for _ in range(n_tasks):
        task = distribution.sample(rng)
        adapted = adapt_model(model, task, inner_steps, inner_lr, weight_decay)
        scores.append(query_accuracy(adapted, task))
    return float(np.mean(scores)) if scores else 0.0


def train_reptile(
    model: nn.Module,
    distribution: TaskDistribution,
    cfg: ReptileConfig,
    rng: np.random.Generator,
) -> list[float]:
    history: list[float] = []

    for _ in range(cfg.meta_steps):
        for _ in range(cfg.tasks_per_step):
            task = distribution.sample(rng)
            adapted = adapt_model(
                model,
                task,
                inner_steps=cfg.inner_steps,
                inner_lr=cfg.inner_lr,
                weight_decay=cfg.weight_decay,
            )
            with torch.no_grad():
                for param, adapted_param in zip(model.parameters(), adapted.parameters()):
                    param.add_(cfg.meta_lr * (adapted_param - param) / cfg.tasks_per_step)

        val_task = distribution.sample(rng)
        adapted = adapt_model(
            model,
            val_task,
            inner_steps=cfg.inner_steps,
            inner_lr=cfg.inner_lr,
            weight_decay=cfg.weight_decay,
        )
        history.append(query_accuracy(adapted, val_task))

    return history
