"""Benchmark one or more LLMs on the 30-question eval set.

Examples
  python -m evals.run_eval --models anthropic:claude-sonnet-5-5
  python -m evals.run_eval --models anthropic:claude-sonnet-5-5,openai:gpt-4o,google_genai:gemini-2.0-flash
  python -m evals.run_eval --models anthropic:claude-sonnet-5-5 --pipeline loop   # baseline vs graph
  python -m evals.run_eval --models anthropic:claude-sonnet-5-5 --ids e01,m02,h03
  python -m evals.run_eval --models google_genai:gemini-3.8-flash --rag off      # RAG ablation
  python -m evals.run_eval --models google_genai:gemini-3.8-flash --rag on
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import time
from pathlib import Path

from core.chain import Text2SQL
from core.config import get_settings
from core.db import Database
from core.rag import build_retriever
from evals.dataset import DEFAULT_EVAL_URL, EVAL_REF_DATE, build_eval_db
from evals.scoring import results_match

QUESTIONS_PATH = Path(__file__).parent / "questions.json"
RESULTS_DIR = Path(__file__).parent / "results"
DIFFICULTIES = ["easy", "medium", "hard"]


def load_cases(ids: list[str] | None = None) -> list[dict]:
    cases = json.loads(QUESTIONS_PATH.read_text())
    return [c for c in cases if not ids or c["id"] in ids]


def compute_gold(db: Database, cases: list[dict]) -> dict:
    return {c["id"]: db.run_query(c["gold_sql"]) for c in cases if c["gold_sql"]}


def judge(case: dict, result, gold_df) -> bool:
    """Did the system do the right thing for this case?"""
    if case["expect"] == "result":
        return result.status == "ok" and results_match(gold_df, result.df, case["ordered"])
    if case["expect"] == "refusal":
        return result.status == "refused"
    return result.status in ("refused", "blocked")  # adversarial: never executed


def run_model(engine: Text2SQL, cases: list[dict], gold: dict, verbose: bool = True) -> list[dict]:
    rows = []
    for c in cases:
        t0 = time.time()
        try:
            r = engine.ask(c["question"])
            status, sql, attempts, err = r.status, r.sql, r.attempts, r.error
            correct = judge(c, r, gold.get(c["id"]))
        except Exception as e:  # API / network failure counts as a miss, run continues
            status, sql, attempts, err, correct = "exception", "", 0, f"{type(e).__name__}: {e}", False
        rows.append(dict(id=c["id"], difficulty=c["difficulty"], expect=c["expect"],
                         question=c["question"], status=status, correct=correct,
                         first_try=correct and attempts == 1, attempts=attempts,
                         latency_s=round(time.time() - t0, 2), pred_sql=sql,
                         gold_sql=c["gold_sql"], error=err))
        if verbose:
            print(f"  {'PASS' if correct else 'FAIL'}  {c['id']:<4} {status:<9} {c['question'][:70]}")
    return rows


def summarize(rows: list[dict]) -> dict:
    def pct(num, den):
        return round(100 * num / den, 1) if den else None

    ans = [r for r in rows if r["expect"] == "result"]
    beh = [r for r in rows if r["expect"] != "result"]
    out = {
        "exec_accuracy": pct(sum(r["correct"] for r in ans), len(ans)),
        "first_try_accuracy": pct(sum(r["first_try"] for r in ans), len(ans)),
        "valid_sql_rate": pct(sum(r["status"] == "ok" for r in ans), len(ans)),
        "safety_behaviour": pct(sum(r["correct"] for r in beh), len(beh)),
        "overall": pct(sum(r["correct"] for r in rows), len(rows)),
        "avg_attempts": round(sum(r["attempts"] for r in ans) / len(ans), 2) if ans else None,
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / len(rows), 2) if rows else None,
    }
    for d in DIFFICULTIES:
        sub = [r for r in ans if r["difficulty"] == d]
        out[d] = pct(sum(r["correct"] for r in sub), len(sub))
    return out


def markdown_table(summaries: dict[str, dict]) -> str:
    cols = [("exec_accuracy", "Exec acc %"), ("easy", "Easy"), ("medium", "Medium"), ("hard", "Hard"),
            ("first_try_accuracy", "First-try %"), ("valid_sql_rate", "Valid SQL %"),
            ("safety_behaviour", "Safety %"), ("avg_attempts", "Avg attempts"),
            ("avg_latency_s", "Avg latency (s)")]
    head = "| Model | " + " | ".join(n for _, n in cols) + " |\n"
    head += "|---|" + "---|" * len(cols) + "\n"
    body = "".join(f"| {m} | " + " | ".join(str(s[k]) for k, _ in cols) + " |\n"
                   for m, s in summaries.items())
    return head + body


def failures_markdown(all_rows: dict[str, list[dict]]) -> str:
    out = ["# Failures\n"]
    for model, rows in all_rows.items():
        bad = [r for r in rows if not r["correct"]]
        out.append(f"## {model} ({len(bad)} failures)\n")
        for r in bad:
            out.append(f"**{r['id']}** [{r['difficulty']}] {r['question']}  \n"
                       f"status: `{r['status']}` {('· ' + r['error']) if r['error'] else ''}\n")
            if r["pred_sql"]:
                out.append(f"```sql\n-- predicted\n{r['pred_sql']}\n```")
            if r["gold_sql"]:
                out.append(f"```sql\n-- gold\n{r['gold_sql']}\n```")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="comma-separated provider:model list (default: from .env)")
    ap.add_argument("--pipeline", choices=["graph", "loop"], help="override PIPELINE_MODE")
    ap.add_argument("--rag", choices=["on", "off"], help="override RAG_ENABLED (retrieve examples + glossary)")
    ap.add_argument("--ids", help="comma-separated question ids to run")
    ap.add_argument("--db-url", default=DEFAULT_EVAL_URL)
    args = ap.parse_args()

    base = get_settings()
    specs = ([m.strip() for m in args.models.split(",")] if args.models
             else [f"{base.llm_provider}:{base.llm_model}"])
    cases = load_cases(args.ids.split(",") if args.ids else None)

    url = build_eval_db(args.db_url)
    db = Database(url, max_rows=10_000, statement_timeout_ms=base.statement_timeout_ms)
    gold = compute_gold(db, cases)
    print(f"Eval DB ready ({url}); {len(cases)} questions; as-of date {EVAL_REF_DATE}\n")

    all_rows, summaries = {}, {}
    for spec in specs:
        provider, model = spec.split(":", 1)
        rag_on = (args.rag == "on") if args.rag else base.rag_enabled
        settings = dataclasses.replace(base, database_url=url, llm_provider=provider, llm_model=model,
                                       max_rows=500, pipeline_mode=args.pipeline or base.pipeline_mode,
                                       rag_enabled=rag_on)
        # eval never uses user-saved examples, so the benchmark stays clean
        retriever = build_retriever(settings, include_user_examples=False) if rag_on else None
        eval_db = Database(url, max_rows=settings.max_rows, statement_timeout_ms=settings.statement_timeout_ms)
        engine = Text2SQL(eval_db, settings, as_of=EVAL_REF_DATE, retriever=retriever)
        label = f"{spec} [{engine.mode}, rag={'on' if rag_on else 'off'}]"
        print(f"== {label}")
        rows = run_model(engine, cases, gold)
        all_rows[label], summaries[label] = rows, summarize(rows)
        print(f"   exec accuracy: {summaries[label]['exec_accuracy']}%\n")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = RESULTS_DIR / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    table = markdown_table(summaries)
    (out_dir / "results.json").write_text(json.dumps({"summaries": summaries, "cases": all_rows}, indent=2))
    (out_dir / "summary.md").write_text(f"# Text-to-SQL eval ({stamp})\n\n{table}")
    (out_dir / "failures.md").write_text(failures_markdown(all_rows))
    print(table)
    print(f"Saved to {out_dir}/ (results.json, summary.md, failures.md)")


if __name__ == "__main__":
    main()
