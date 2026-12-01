"""
EnterpriseIQ unified evaluation runner.

Full run:
    python -m evaluation.run_evaluation

Local report-only run (no retrieval or answer-generation API calls):
    python -m evaluation.run_evaluation --reports-only

Run selected stages:
    python -m evaluation.run_evaluation --retrieval --answer --reports
"""

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

STAGES = {
    "retrieval": "evaluation.retrieval_evaluator",
    "answer": "evaluation.answer_evaluator",
    "citation": "evaluation.citation_evaluator",
    "abstention": "evaluation.abstention_evaluator",
}


def run_stage(stage_name, module_name):
    print("\n" + "=" * 75, flush=True)
    print(f"ENTERPRISEIQ - RUNNING {stage_name.upper()} EVALUATION", flush=True)
    print("=" * 75, flush=True)

    command = [sys.executable, "-m", module_name]

    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=False,
        )
    except OSError as error:
        print(f"Could not start {stage_name} evaluator: {error}", flush=True)
        return False

    if completed.returncode != 0:
        print(
            f"{stage_name.title()} evaluation failed "
            f"(exit code {completed.returncode}).",
            flush=True,
        )
        return False

    print(f"{stage_name.title()} evaluation completed.", flush=True)
    return True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run EnterpriseIQ retrieval, answer, citation and abstention evaluations."
    )

    parser.add_argument(
        "--reports-only",
        action="store_true",
        help="Run citation and abstention report generation only; no RAG/LLM evaluation.",
    )
    parser.add_argument(
        "--retrieval",
        action="store_true",
        help="Run retrieval evaluation.",
    )
    parser.add_argument(
        "--answer",
        action="store_true",
        help="Run answer evaluation (uses the configured LLM and may consume API quota).",
    )
    parser.add_argument(
        "--reports",
        action="store_true",
        help="Run citation and abstention report generation.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.reports_only:
        selected_stages = ["citation", "abstention"]
    elif args.retrieval or args.answer or args.reports:
        selected_stages = []
        if args.retrieval:
            selected_stages.append("retrieval")
        if args.answer:
            selected_stages.append("answer")
        if args.reports:
            selected_stages.extend(["citation", "abstention"])
    else:
        # Default full pipeline.
        selected_stages = ["retrieval", "answer", "citation", "abstention"]

    print("\n" + "=" * 75)
    print("ENTERPRISEIQ - UNIFIED EVALUATION PIPELINE")
    print("=" * 75)
    print("Selected stages:", " -> ".join(selected_stages))

    if "answer" in selected_stages:
        print(
            "\nNOTE: Answer evaluation calls the configured LLM. "
            "It can consume Groq tokens. The evaluator is resumable."
        )

    results = {}
    for stage in selected_stages:
        success = run_stage(stage, STAGES[stage])
        results[stage] = "COMPLETED" if success else "FAILED"

        # Do not produce downstream reports from a failed answer/retrieval
        # run unless the user explicitly chose the reports-only mode.
        if not success:
            print(
                "\nStopping the pipeline because a stage failed. "
                "Existing report files have been left untouched by this runner."
            )
            break

    print("\n" + "=" * 75)
    print("UNIFIED EVALUATION PIPELINE SUMMARY")
    print("=" * 75)
    for stage, status in results.items():
        print(f"{stage.title():<15} {status}")

    if results and all(status == "COMPLETED" for status in results.values()):
        print("\nAll selected evaluation stages completed.")
    else:
        print("\nPipeline did not complete all selected stages.")

    print("\nReports directory:")
    print(PROJECT_ROOT / "evaluation" / "reports")


if __name__ == "__main__":
    main()
