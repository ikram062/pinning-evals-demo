"""Run the eval set against the pinned model. Exit code 1 if quality drops below the threshold.

CI uses the exit code: non-zero -> red pipeline -> the change (or the drift) is blocked.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import classifier  # noqa: E402

THRESHOLD = float(os.environ.get("EVAL_THRESHOLD", "0.9"))  # LLM output can vary run to run
CASES = json.loads((Path(__file__).parent / "cases.json").read_text())


def main() -> int:
    rows, correct, valid = [], 0, 0

    for case in CASES:
        try:
            raw = classifier.classify_raw(case["text"])
        except classifier.ApiError as e:
            print(f"API ERROR for model {classifier.MODEL}: {e}")
            if e.status == 404:
                print("Model not found: wrong ID, or it was retired.")
            return 2
        label = classifier.parse_label(raw)
        is_valid = label is not None
        is_correct = label == case["expected"]
        valid += is_valid
        correct += is_correct
        rows.append({**case, "raw": raw, "label": label, "valid_json": is_valid, "correct": is_correct})
        time.sleep(float(os.environ.get("EVAL_SLEEP", "4")))  # stay under free-tier rate limits

    n = len(CASES)
    accuracy, format_rate = correct / n, valid / n
    passed = accuracy >= THRESHOLD

    print(f"model={classifier.MODEL} drift_simulated={os.environ.get('SIMULATE_DRIFT') == '1'}")
    for r in rows:
        mark = "PASS" if r["correct"] else "FAIL"
        print(f"  {mark}  expected={r['expected']:<16} got={r['label']}")
    print(f"accuracy={accuracy:.0%}  valid_json={format_rate:.0%}  threshold={THRESHOLD:.0%}")
    print("RESULT:", "PASS" if passed else "FAIL")

    Path("results.json").write_text(json.dumps(
        {"model": classifier.MODEL, "accuracy": accuracy, "valid_json": format_rate, "rows": rows}, indent=2))

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(f"### Eval result: {'PASS' if passed else 'FAIL'}\n\n")
            f.write("| model | accuracy | valid JSON | threshold |\n|---|---|---|---|\n")
            f.write(f"| `{classifier.MODEL}` | {accuracy:.0%} | {format_rate:.0%} | {THRESHOLD:.0%} |\n")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
