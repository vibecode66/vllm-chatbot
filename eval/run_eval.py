"""Retrieval evaluation: Recall@5 and MRR on eval/gold_questions.jsonl.

A hit = a retrieved chunk whose [start_sec - TOL, end_sec + TOL] contains the expected timestamp.
Not-found questions pass when the best rerank score is below RERANK_MIN_SCORE.

Usage:  python -m eval.run_eval [--k 5] [--answers]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag import config
from rag.parsing import ts_to_sec
from rag.retrieve import refresh_index, retrieve

TOL = 90
GOLD = Path(__file__).with_name("gold_questions.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--answers", action="store_true", help="also generate answers (uses the LLM)")
    args = ap.parse_args()

    print(f"Index: {refresh_index()} chunks")
    rows = [json.loads(l) for l in GOLD.read_text().splitlines() if l.strip()]
    results, hits, rr, nf_ok, n_in, n_nf = [], 0, 0.0, 0, 0, 0
    for r in rows:
        ret = retrieve(r["question"])
        ranked = ret.ranked[: args.k]
        rec = {"id": r["id"], "question": r["question"], "top_score": round(ret.top_score, 3),
               "retrieved": [c["start_ts"] for c in ranked]}
        if r["expected_ts"] is None:
            n_nf += 1
            ok = ret.top_score < config.RERANK_MIN_SCORE
            nf_ok += ok
            rec["pass"] = ok
        else:
            n_in += 1
            t = ts_to_sec(r["expected_ts"])
            rank = next((i + 1 for i, c in enumerate(ranked)
                         if c["start_sec"] - TOL <= t <= c["end_sec"] + TOL), None)
            hits += rank is not None
            rr += 1.0 / rank if rank else 0.0
            rec.update(expected=r["expected_ts"], rank=rank, pass_=rank is not None)
        if args.answers:
            from rag.answer import answer_stream
            rec["answer"] = list(answer_stream(r["question"]))[-1]
        results.append(rec)
        print(f"{r['id']:>5}  {'OK ' if rec.get('pass', rec.get('pass_')) else 'MISS'}  "
              f"score={rec['top_score']:.2f}  {r['question'][:70]}")

    summary = {
        f"recall@{args.k}": round(hits / max(n_in, 1), 3),
        "mrr": round(rr / max(n_in, 1), 3),
        "not_found_accuracy": round(nf_ok / max(n_nf, 1), 3),
        "questions": n_in, "not_found_questions": n_nf,
    }
    print(json.dumps(summary, indent=2))
    Path(__file__).with_name("results.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2))


if __name__ == "__main__":
    main()
