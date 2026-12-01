"""Quick accuracy check: run the 20 labelled claims through the same checker.

Usage (from the backend folder, venv active):  python evaluate.py
"""
import json
import sys
from pathlib import Path

from main import Checker

DATA = Path(__file__).parent / "data"


def main() -> int:
    passages = {p["id"]: p["reference"] for p in json.loads((DATA / "sample_data.json").read_text(encoding="utf-8"))["passages"]}
    claims = json.loads((DATA / "eval_claims.json").read_text(encoding="utf-8"))

    print("Loading models (first run downloads ~1 GB)...")
    try:
        checker = Checker()
    except Exception as e:
        print(f"ERROR: models could not be loaded, so nothing was evaluated.\n  {type(e).__name__}: {e}")
        return 1

    rows = []
    for item in claims:
        out = checker.check(passages[item["passage_id"]], item["claim"])["claims"][0]
        pred = out["label"].replace(" ", "_")  # "NOT FOUND" -> "NOT_FOUND"
        rows.append({**item, "pred": pred, "ent": out["entailment"], "con": out["contradiction"]})

    # Three-class accuracy
    exact = sum(r["pred"] == r["label"] for r in rows)

    # Binary: positive = "hallucinated" (CONTRADICTED or NOT_FOUND) vs SUPPORTED
    def is_pos(label: str) -> bool:
        return label != "SUPPORTED"

    tp = sum(is_pos(r["label"]) and is_pos(r["pred"]) for r in rows)
    fp = sum((not is_pos(r["label"])) and is_pos(r["pred"]) for r in rows)
    fn = sum(is_pos(r["label"]) and (not is_pos(r["pred"])) for r in rows)
    tn = sum((not is_pos(r["label"])) and (not is_pos(r["pred"])) for r in rows)
    binary_acc = (tp + tn) / len(rows)
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")

    print(f"\nClaims evaluated: {len(rows)}")
    print(f"3-class accuracy (SUPPORTED/CONTRADICTED/NOT_FOUND): {exact}/{len(rows)} = {exact/len(rows):.1%}")
    print(f"Binary 'hallucinated' accuracy: {binary_acc:.1%}")
    print(f"Binary precision (hallucinated): {precision:.1%}")
    print(f"Binary recall    (hallucinated): {recall:.1%}")
    print(f"Confusion (binary): TP={tp} FP={fp} FN={fn} TN={tn}")

    mistakes = [r for r in rows if r["pred"] != r["label"]]
    print(f"\nMistakes ({len(mistakes)}):")
    if mistakes:
        print(f"{'expected':<13}{'predicted':<13}{'ent':>6}{'con':>6}  claim")
        for r in mistakes:
            print(f"{r['label']:<13}{r['pred']:<13}{r['ent']:>6.2f}{r['con']:>6.2f}  {r['claim']}")
    else:
        print("  none (20 claims is a tiny set - do not over-trust this).")
    print("\nNote: only 20 claims, written by the same person who wrote the passages. Treat this as a smoke test, not a benchmark.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
