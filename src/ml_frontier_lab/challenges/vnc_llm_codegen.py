from __future__ import annotations

from dataclasses import dataclass
import json
import os
import random
from typing import Any

from ml_frontier_lab.challenges.vnc_dsl import (
    ALLOWED_ACCEPT_RULES,
    ALLOWED_INIT_STRATEGIES,
    ALLOWED_OPERATOR_NAMES,
    ALLOWED_SELECT_STRATEGIES,
    OperatorSpec,
    ProgramAST,
    validate_program,
)


@dataclass
class MutationEdit:
    edit_type: str
    target_path: str
    new_node_or_value: Any
    rationale: str
    expected_effect: str


def parse_mutation_json(raw_text: str) -> list[MutationEdit]:
    parsed = json.loads(raw_text)
    if not isinstance(parsed, dict) or "edits" not in parsed:
        raise ValueError("Mutation response must be a JSON object with 'edits'")

    edits_raw = parsed["edits"]
    if not isinstance(edits_raw, list):
        raise ValueError("'edits' must be a list")

    edits: list[MutationEdit] = []
    for item in edits_raw:
        if not isinstance(item, dict):
            raise ValueError("Each edit must be an object")
        edits.append(
            MutationEdit(
                edit_type=str(item["edit_type"]),
                target_path=str(item["target_path"]),
                new_node_or_value=item.get("new_node_or_value"),
                rationale=str(item.get("rationale", "")),
                expected_effect=str(item.get("expected_effect", "explore")),
            )
        )
    return edits


class BaseCodegenProvider:
    def propose_mutations(
        self,
        parent_program: ProgramAST,
        parent_score: int,
        best_score: int,
        attempts: int = 3,
    ) -> list[MutationEdit]:
        raise NotImplementedError


class DeterministicFallbackCodegen(BaseCodegenProvider):
    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def propose_mutations(
        self,
        parent_program: ProgramAST,
        parent_score: int,
        best_score: int,
        attempts: int = 3,
    ) -> list[MutationEdit]:
        del parent_score, best_score, attempts
        op_name = self.rng.choice(sorted(ALLOWED_OPERATOR_NAMES))
        return [
            MutationEdit(
                edit_type="insert_op",
                target_path="operator_pipeline",
                new_node_or_value={"name": op_name, "params": {"pair_trials": self.rng.randint(16, 128)}},
                rationale="Inject diverse operator",
                expected_effect="explore",
            ),
            MutationEdit(
                edit_type="tune_param",
                target_path="budget_policy.max_swaps",
                new_node_or_value=self.rng.randint(128, 768),
                rationale="Adjust swap budget",
                expected_effect="exploit",
            ),
        ]


class OpenAICodegenProvider(BaseCodegenProvider):
    def __init__(self, model: str, seed: int = 0) -> None:
        self.model = model
        self.seed = seed
        self._client: Any | None = None

    def _client_or_raise(self) -> Any:
        if self._client is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is required for OpenAI codegen provider")
            try:
                from openai import OpenAI
            except Exception as exc:  # pragma: no cover
                raise RuntimeError("openai package required: pip install -e '.[llm]'") from exc
            self._client = OpenAI(api_key=api_key)
        return self._client

    def _prompt(self, program: ProgramAST, parent_score: int, best_score: int) -> str:
        allowed_ops = sorted(ALLOWED_OPERATOR_NAMES)
        return (
            "You are evolving a safe DSL AST for graph matching.\n"
            "Return ONLY valid JSON with top-level key 'edits'.\n"
            "Each edit must include keys: edit_type,target_path,new_node_or_value,rationale,expected_effect.\n"
            "Allowed edit_type: insert_op,delete_op,replace_op,tune_param,rewrite_block.\n"
            "Allowed expected_effect: explore,exploit,stabilize.\n"
            f"Allowed operators: {allowed_ops}.\n"
            f"Parent score: {parent_score}; best score: {best_score}.\n"
            f"Program JSON: {json.dumps(program.to_dict(), sort_keys=True)}\n"
            "Propose 2-5 edits that preserve safety constraints."
        )

    def propose_mutations(
        self,
        parent_program: ProgramAST,
        parent_score: int,
        best_score: int,
        attempts: int = 3,
    ) -> list[MutationEdit]:
        client = self._client_or_raise()
        prompt = self._prompt(parent_program, parent_score, best_score)

        for _ in range(max(1, attempts)):
            response = client.responses.create(
                model=self.model,
                input=[
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": prompt}],
                    }
                ],
                temperature=0.8,
            )
            text = response.output_text
            try:
                return parse_mutation_json(text)
            except Exception:
                continue

        raise RuntimeError("Failed to parse valid mutation JSON from OpenAI model")


def _set_attr_path(obj: Any, path: str, value: Any) -> None:
    parts = path.split(".")
    cur = obj
    for part in parts[:-1]:
        if part.endswith("]") and "[" in part:
            name, idx_s = part[:-1].split("[", 1)
            idx = int(idx_s)
            cur = getattr(cur, name)[idx]
        else:
            cur = getattr(cur, part)

    leaf = parts[-1]
    if leaf.endswith("]") and "[" in leaf:
        name, idx_s = leaf[:-1].split("[", 1)
        idx = int(idx_s)
        getattr(cur, name)[idx] = value
    else:
        setattr(cur, leaf, value)


def apply_mutation_edits(program: ProgramAST, edits: list[MutationEdit]) -> ProgramAST:
    mutated = ProgramAST.from_dict(program.to_dict())

    for edit in edits:
        if edit.edit_type == "insert_op":
            node = edit.new_node_or_value or {}
            name = str(node.get("name", "RANK_SWAP"))
            params = dict(node.get("params", {}))
            mutated.operator_pipeline.append(OperatorSpec(name=name, params=params))
        elif edit.edit_type == "delete_op":
            if mutated.operator_pipeline:
                mutated.operator_pipeline.pop(-1)
        elif edit.edit_type == "replace_op":
            node = edit.new_node_or_value or {}
            idx = int(node.get("index", max(0, len(mutated.operator_pipeline) - 1)))
            idx = max(0, min(idx, len(mutated.operator_pipeline) - 1))
            name = str(node.get("name", "RANK_SWAP"))
            params = dict(node.get("params", {}))
            if mutated.operator_pipeline:
                mutated.operator_pipeline[idx] = OperatorSpec(name=name, params=params)
        elif edit.edit_type == "tune_param":
            _set_attr_path(mutated, edit.target_path, edit.new_node_or_value)
        elif edit.edit_type == "rewrite_block":
            block = edit.target_path
            value = edit.new_node_or_value or {}
            if block == "init_strategy":
                mutated.init_strategy.strategy = str(value.get("strategy", mutated.init_strategy.strategy))
                mutated.init_strategy.params = dict(value.get("params", mutated.init_strategy.params))
            elif block == "candidate_selector":
                mutated.candidate_selector.strategy = str(value.get("strategy", mutated.candidate_selector.strategy))
                mutated.candidate_selector.params = dict(value.get("params", mutated.candidate_selector.params))
            elif block == "acceptance_rule":
                mutated.acceptance_rule.rule = str(value.get("rule", mutated.acceptance_rule.rule))
                mutated.acceptance_rule.params = dict(value.get("params", mutated.acceptance_rule.params))

    if not mutated.operator_pipeline:
        mutated.operator_pipeline.append(OperatorSpec(name="RANK_SWAP", params={"swap_budget": 32, "alpha": 1.0}))

    # Clamp enums and key budget fields for safety.
    if mutated.init_strategy.strategy not in ALLOWED_INIT_STRATEGIES:
        mutated.init_strategy.strategy = "benchmark"
    if mutated.candidate_selector.strategy not in ALLOWED_SELECT_STRATEGIES:
        mutated.candidate_selector.strategy = "top_gap"
    if mutated.acceptance_rule.rule not in ALLOWED_ACCEPT_RULES:
        mutated.acceptance_rule.rule = "improve_estimate"

    mutated.budget_policy.max_steps = int(max(1, min(5_000, mutated.budget_policy.max_steps)))
    mutated.budget_policy.max_swaps = int(max(0, min(20_000, mutated.budget_policy.max_swaps)))
    mutated.budget_policy.repair_passes = int(max(0, min(50, mutated.budget_policy.repair_passes)))

    errors = validate_program(mutated)
    if errors:
        return ProgramAST.from_dict(program.to_dict())
    return mutated


def recombine_programs(parent_a: ProgramAST, parent_b: ProgramAST) -> ProgramAST:
    ops_a = parent_a.operator_pipeline
    ops_b = parent_b.operator_pipeline

    interleaved: list[OperatorSpec] = []
    for i in range(max(len(ops_a), len(ops_b))):
        if i < len(ops_a):
            interleaved.append(OperatorSpec(name=ops_a[i].name, params=dict(ops_a[i].params)))
        if i < len(ops_b):
            interleaved.append(OperatorSpec(name=ops_b[i].name, params=dict(ops_b[i].params)))
    interleaved = interleaved[:6] if interleaved else [OperatorSpec(name="RANK_SWAP", params={"swap_budget": 32, "alpha": 1.0})]

    child = ProgramAST.from_dict(parent_a.to_dict())
    child.operator_pipeline = interleaved
    child.budget_policy.max_swaps = int((parent_a.budget_policy.max_swaps + parent_b.budget_policy.max_swaps) / 2)
    child.budget_policy.max_steps = int((parent_a.budget_policy.max_steps + parent_b.budget_policy.max_steps) / 2)
    child.budget_policy.repair_passes = max(parent_a.budget_policy.repair_passes, parent_b.budget_policy.repair_passes)

    errors = validate_program(child)
    if errors:
        return ProgramAST.from_dict(parent_a.to_dict())
    return child
