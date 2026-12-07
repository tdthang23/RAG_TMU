"""One CLI for build, index, query and E0–E3 experiments."""
import argparse
import json
from pathlib import Path

from .io import config, passages


def _runner(cfg):
    from .retrieval import HybridRetriever
    from .llm import QwenLocalClient
    items = passages(Path(cfg["output_dir"]) / "passages.jsonl")
    ret = HybridRetriever(items, cfg)
    try:
        qwen = QwenLocalClient(**cfg.get("llm", {}))
    except Exception:
        ret.close()
        raise
    from .experiments import Runner
    r = cfg["retrieval"]
    return Runner(ret, qwen, int(r.get("top_k", 5)), int(r.get("candidate_k", 30))), ret, qwen


def main(argv=None):
    ap = argparse.ArgumentParser(description="RAG_TMU pipeline: ingestion, retrieval, E0-E3")
    ap.add_argument("command", choices=["ingest", "index", "ask", "evaluate", "report", "doctor"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["E0", "E1", "E2", "E3"], default="E3")
    ap.add_argument("--question")
    ap.add_argument("--dataset", help="QA JSONL: qa_id, question, gold_passage_ids")
    ap.add_argument("--output", default="results/predictions.jsonl")
    args = ap.parse_args(argv)
    cfg = config(args.config)
    if args.command == "doctor":
        from .llm import QwenLocalClient
        qwen = QwenLocalClient(**cfg.get("llm", {}))
        try:
            status = qwen.check_connection()
            print(json.dumps(status, ensure_ascii=False, indent=2))
            if not status["installed"]:
                print(f"Chưa tải model. Hãy chạy: ollama pull {qwen.model}")
                return 1
            return 0
        finally:
            qwen.close()
    if args.command == "ingest":
        from .ingestion.pipeline import build
        data = build(cfg)
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 1 if data["documents_failed"] else 0
    if args.command == "report":
        path = Path(cfg["output_dir"]) / "quality_report.json"
        print(path.read_text(encoding="utf-8"))
        return 0
    if args.command == "index":
        from .retrieval import index_corpus
        path = Path(cfg["output_dir"]) / "passages.jsonl"
        data = index_corpus(passages(path), cfg, path)
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    runner, ret, qwen = _runner(cfg)
    try:
        if args.command == "ask":
            if not args.question:
                ap.error("'ask' cần --question")
            result = runner.run(args.question, args.mode)
        else:
            if not args.dataset:
                ap.error("'evaluate' cần --dataset")
            from .evaluation import evaluate
            result = evaluate(runner, args.dataset, args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        ret.close()
        qwen.close()
