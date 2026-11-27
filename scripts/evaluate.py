"""Run the offline evaluation suite and print a comparison of retrieval modes.

Usage:
    python scripts/evaluate.py [--golden eval/golden.jsonl] [--min-recall 0.8]

Exits non-zero if recall@k falls below --min-recall, so it can gate CI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag.evaluation import evaluate, load_golden
from rag.pipeline import RAGPipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default="eval/golden.jsonl")
    parser.add_argument("--data", default="data/docs")
    parser.add_argument("--min-recall", type=float, default=0.8)
    parser.add_argument("--output", default=None, help="optional path for a JSON report")
    args = parser.parse_args()

    pipeline = RAGPipeline()
    pipeline.ingest_directory(args.data)
    golden = load_golden(args.golden)

    results = {}
    print(f"{'mode':<8} {'recall@k':>9} {'mrr':>6} {'keywords':>9} {'grounded':>9} {'refusal':>8}")
    for mode in ("dense", "sparse", "hybrid"):
        report = evaluate(pipeline, golden, mode=mode)
        s = report.summary()
        results[mode] = s
        print(f"{mode:<8} {s['recall_at_k']:>9.3f} {s['mrr']:>6.3f} {s['keyword_hit_rate']:>9.3f} "
              f"{s['groundedness_rate']:>9.3f} {s['refusal_accuracy']:>8.3f}")

    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2))

    if results["hybrid"]["recall_at_k"] < args.min_recall:
        print(f"FAIL: hybrid recall@k below {args.min_recall}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
