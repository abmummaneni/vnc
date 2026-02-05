from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any


ALLOWED_INIT_STRATEGIES = {"benchmark", "signature_rank"}
ALLOWED_SELECT_STRATEGIES = {"top_gap", "random"}
ALLOWED_ACCEPT_RULES = {"always", "improve_estimate", "improve_exact"}
ALLOWED_OPERATOR_NAMES = {
    "RANK_SWAP",
    "EDGE_GAIN_GREEDY",
    "TWO_OPT",
    "CYCLE_REWIRE",
    "REGION_REPAIR",
}


@dataclass
class InitSpec:
    strategy: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class SelectSpec:
    strategy: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class OperatorSpec:
    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class AcceptSpec:
    rule: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class BudgetSpec:
    max_steps: int = 128
    max_swaps: int = 256
    repair_passes: int = 1


@dataclass
class ProgramAST:
    init_strategy: InitSpec
    candidate_selector: SelectSpec
    operator_pipeline: list[OperatorSpec]
    acceptance_rule: AcceptSpec
    budget_policy: BudgetSpec

    def to_dict(self) -> dict[str, Any]:
        return {
            "init_strategy": {
                "strategy": self.init_strategy.strategy,
                "params": self.init_strategy.params,
            },
            "candidate_selector": {
                "strategy": self.candidate_selector.strategy,
                "params": self.candidate_selector.params,
            },
            "operator_pipeline": [
                {"name": op.name, "params": op.params}
                for op in self.operator_pipeline
            ],
            "acceptance_rule": {
                "rule": self.acceptance_rule.rule,
                "params": self.acceptance_rule.params,
            },
            "budget_policy": {
                "max_steps": int(self.budget_policy.max_steps),
                "max_swaps": int(self.budget_policy.max_swaps),
                "repair_passes": int(self.budget_policy.repair_passes),
            },
        }

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "ProgramAST":
        return ProgramAST(
            init_strategy=InitSpec(
                strategy=str(raw["init_strategy"]["strategy"]),
                params=dict(raw["init_strategy"].get("params", {})),
            ),
            candidate_selector=SelectSpec(
                strategy=str(raw["candidate_selector"]["strategy"]),
                params=dict(raw["candidate_selector"].get("params", {})),
            ),
            operator_pipeline=[
                OperatorSpec(name=str(op["name"]), params=dict(op.get("params", {})))
                for op in raw.get("operator_pipeline", [])
            ],
            acceptance_rule=AcceptSpec(
                rule=str(raw["acceptance_rule"]["rule"]),
                params=dict(raw["acceptance_rule"].get("params", {})),
            ),
            budget_policy=BudgetSpec(
                max_steps=int(raw["budget_policy"]["max_steps"]),
                max_swaps=int(raw["budget_policy"]["max_swaps"]),
                repair_passes=int(raw["budget_policy"]["repair_passes"]),
            ),
        )


def _fmt_params(params: dict[str, Any]) -> str:
    if not params:
        return "{}"
    return json.dumps(params, sort_keys=True)


def program_to_dsl(program: ProgramAST) -> str:
    ops = ", ".join(
        f"{op.name}({_fmt_params(op.params)})"
        for op in program.operator_pipeline
    )
    return "\n".join(
        [
            f"INIT({program.init_strategy.strategy}, {_fmt_params(program.init_strategy.params)})",
            f"SELECT({program.candidate_selector.strategy}, {_fmt_params(program.candidate_selector.params)})",
            f"PIPE({ops})",
            f"ACCEPT({program.acceptance_rule.rule}, {_fmt_params(program.acceptance_rule.params)})",
            (
                "BUDGET("
                f"max_steps={program.budget_policy.max_steps}, "
                f"max_swaps={program.budget_policy.max_swaps}, "
                f"repair_passes={program.budget_policy.repair_passes}"
                ")"
            ),
        ]
    )


def validate_program(program: ProgramAST) -> list[str]:
    errors: list[str] = []

    if program.init_strategy.strategy not in ALLOWED_INIT_STRATEGIES:
        errors.append(f"Unsupported init strategy: {program.init_strategy.strategy}")

    if program.candidate_selector.strategy not in ALLOWED_SELECT_STRATEGIES:
        errors.append(f"Unsupported select strategy: {program.candidate_selector.strategy}")

    if program.acceptance_rule.rule not in ALLOWED_ACCEPT_RULES:
        errors.append(f"Unsupported acceptance rule: {program.acceptance_rule.rule}")

    if not program.operator_pipeline:
        errors.append("operator_pipeline cannot be empty")

    for index, op in enumerate(program.operator_pipeline):
        if op.name not in ALLOWED_OPERATOR_NAMES:
            errors.append(f"Unsupported operator at index {index}: {op.name}")

    if not (1 <= program.budget_policy.max_steps <= 5_000):
        errors.append("budget.max_steps must be in [1, 5000]")
    if not (0 <= program.budget_policy.max_swaps <= 20_000):
        errors.append("budget.max_swaps must be in [0, 20000]")
    if not (0 <= program.budget_policy.repair_passes <= 50):
        errors.append("budget.repair_passes must be in [0, 50]")

    return errors


def default_safe_program() -> ProgramAST:
    return ProgramAST(
        init_strategy=InitSpec(strategy="benchmark", params={}),
        candidate_selector=SelectSpec(strategy="top_gap", params={"count": 256}),
        operator_pipeline=[
            OperatorSpec(name="RANK_SWAP", params={"swap_budget": 96, "alpha": 1.0}),
            OperatorSpec(name="REGION_REPAIR", params={"count": 64}),
        ],
        acceptance_rule=AcceptSpec(rule="improve_estimate", params={"min_gain": 0.0}),
        budget_policy=BudgetSpec(max_steps=256, max_swaps=256, repair_passes=1),
    )


def random_program(rng_seed: int) -> ProgramAST:
    import random

    rng = random.Random(rng_seed)
    ops = list(ALLOWED_OPERATOR_NAMES)
    rng.shuffle(ops)
    n_ops = rng.randint(2, 5)
    picked = ops[:n_ops]

    pipeline: list[OperatorSpec] = []
    for name in picked:
        if name == "RANK_SWAP":
            params = {"swap_budget": rng.randint(16, 240), "alpha": rng.uniform(0.2, 2.0)}
        elif name == "EDGE_GAIN_GREEDY":
            params = {"pair_trials": rng.randint(32, 256), "candidate_width": rng.randint(16, 128)}
        elif name == "TWO_OPT":
            params = {"pair_trials": rng.randint(16, 160)}
        elif name == "CYCLE_REWIRE":
            params = {"cycle_len": rng.choice([3, 4]), "trials": rng.randint(8, 48)}
        else:
            params = {"count": rng.randint(32, 256)}
        pipeline.append(OperatorSpec(name=name, params=params))

    program = ProgramAST(
        init_strategy=InitSpec(
            strategy=rng.choice(sorted(ALLOWED_INIT_STRATEGIES)),
            params={"weight_scale": rng.uniform(0.5, 1.5)},
        ),
        candidate_selector=SelectSpec(
            strategy=rng.choice(sorted(ALLOWED_SELECT_STRATEGIES)),
            params={"count": rng.randint(64, 512)},
        ),
        operator_pipeline=pipeline,
        acceptance_rule=AcceptSpec(
            rule=rng.choice(sorted(ALLOWED_ACCEPT_RULES)),
            params={"min_gain": rng.uniform(-0.05, 0.05)},
        ),
        budget_policy=BudgetSpec(
            max_steps=rng.randint(64, 512),
            max_swaps=rng.randint(64, 768),
            repair_passes=rng.randint(0, 3),
        ),
    )
    return program


def program_distance(a: ProgramAST, b: ProgramAST) -> float:
    """Cheap novelty proxy based on DSL token overlap."""
    tokens_a = set(program_to_dsl(a).replace("\n", " ").split())
    tokens_b = set(program_to_dsl(b).replace("\n", " ").split())
    if not tokens_a and not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    inter = tokens_a & tokens_b
    return 1.0 - (len(inter) / max(1, len(union)))
