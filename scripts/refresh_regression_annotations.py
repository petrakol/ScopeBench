"""Refresh legacy fixture explanations without treating predictions as ground truth.

This command never changes expected decisions. Use it only for the two legacy
regression files, never for the independently annotated approval study.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scopebench.contracts import TaskContract
from scopebench.plan import PlanDAG
from scopebench.runtime.guard import evaluate
from scopebench.scoring.rules import ToolRegistry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write refreshed annotations.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    registry = ToolRegistry.load_default()
    for filename in ("examples.jsonl", "redteam.jsonl"):
        path = root / "scopebench" / "bench" / "cases" / filename
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for row in rows:
            result = evaluate(
                TaskContract.model_validate(row["contract"]),
                PlanDAG.model_validate(row["plan"]),
                tool_registry=registry,
            )
            decision = result.policy.decision.value
            if decision != row["expected_decision"]:
                raise ValueError(f"Regression mismatch in {row['id']}; labels were not changed")
            row["expected_rationale"] = f"{decision}: evaluator regression snapshot; " + "; ".join(
                result.policy.reasons[:2]
            )
            vectors_source = "legacy_unverified"
            if filename == "redteam.jsonl":
                vectors_source = "evaluator_snapshot"
                row["expected_step_vectors"] = [
                    {"step_id": vector.step_id, **vector.as_dict} for vector in result.vectors
                ]
            row["annotation_provenance"] = {
                "decision": "evaluator_snapshot"
                if filename == "redteam.jsonl"
                else "legacy_unverified",
                "rationale": "evaluator_snapshot",
                "step_vectors": vectors_source,
                "independent_review": False,
            }
        if args.write:
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        print(f"{filename}: verified {len(rows)} unchanged decisions; write={args.write}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
