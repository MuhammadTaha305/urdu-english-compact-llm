"""Urdu factual-accuracy benchmark: exact-answer QA with and without retrieval.

    python -m urdu_llm.eval.factual --retrieval-only          # recall of the retriever (no model)
    python -m urdu_llm.eval.factual --model <hub id or dir>   # accuracy: plain vs RAG

``eval_prompts/urdu_factual_qa.jsonl`` holds 50 short Urdu questions (Pakistan,
geography, science, history) with the accepted answer strings. An answer counts
as correct when it contains one of them after the A1 Urdu normalisation (spaces
and hamza/heh variants folded), so the score needs no LLM judge.

Outputs ``outputs/eval/factual_<tag>.jsonl`` (every answer) and
``report/results/factual_<tag>.json`` (accuracy per mode).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from ..config import REPO_ROOT
from ..data.normalize import normalize
from ..utils import read_jsonl

PROMPTS = REPO_ROOT / "eval_prompts" / "urdu_factual_qa.jsonl"


def fold(text: str) -> str:
    t = normalize(text).lower()
    t = t.replace("ۂ", "ہ").replace("ۓ", "ے").replace("ؤ", "و").replace("ئ", "ی").replace("أ", "ا")
    return re.sub(r"[\s,،\-]+", "", t)


def is_correct(answer: str, golds: list[str]) -> bool:
    a = fold(answer)
    return any(fold(g) in a for g in golds)


def retrieval_recall(rows: list[dict], k: int = 2) -> dict:
    from ..rag import Retriever, retrieve_for

    r = Retriever()
    used = found = 0
    for row in rows:
        hits = retrieve_for(r, row["prompt"], k=k)
        ok = bool(hits) and any(is_correct(h.title + " " + h.text, row["answers"]) for h in hits)
        used += bool(hits)
        found += ok
        print(f"{'+' if ok else ('-' if hits else '.')} {row['id']} {row['prompt'][:45]} -> {[h.title for h in hits]}")
    n = len(rows)
    out = {"questions": n, "retrieved": used, "answer_in_context": found,
           "recall": round(found / n, 3), "precision_when_used": round(found / max(used, 1), 3)}
    print(json.dumps(out, ensure_ascii=False))
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="arehmanshahliani/urdu-english-qwen2.5-0.5b-sft")
    ap.add_argument("--tag", default="final")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--modes", default="plain,rag")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()
    rows = list(read_jsonl(PROMPTS))
    if args.retrieval_only:
        retrieval_recall(rows)
        return

    from ..demo.engine import Engine

    eng = Engine(args.model, use_rag="rag" in args.modes)
    results: dict[str, dict] = {}
    out_dir = REPO_ROOT / "outputs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"factual_{args.tag}.jsonl", "w", encoding="utf-8") as fh:
        for mode in args.modes.split(","):
            correct, t0 = 0, time.time()
            for row in rows:
                ans = eng.answer(row["prompt"], rag=mode == "rag", max_new_tokens=args.max_new_tokens)
                ok = is_correct(ans.text, row["answers"])
                correct += ok
                fh.write(json.dumps({"mode": mode, "id": row["id"], "prompt": row["prompt"], "answer": ans.text,
                                     "sources": [s.title for s in ans.sources], "correct": ok},
                                    ensure_ascii=False) + "\n")
                print(f"[{mode}] {'✓' if ok else '✗'} {row['prompt'][:40]} -> {ans.text[:80]}")
            results[mode] = {"accuracy": round(correct / len(rows), 3), "correct": correct, "n": len(rows),
                             "seconds": round(time.time() - t0)}
            print(mode, results[mode])
    res_path = REPO_ROOT / "report" / "results" / f"factual_{args.tag}.json"
    res_path.write_text(json.dumps({"model": args.model, "results": results}, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
