"""Configuration and corpus reader: do not modify corpus schema."""
from pathlib import Path
import json
import yaml


def config(path: str = "config.yaml") -> dict:
    file = Path(path).resolve()
    result = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    # Paths should be relative to config location, not the terminal's cwd.
    for key in ("input_dir", "output_dir", "metadata_registry"):
        if result.get(key):
            loc = Path(result[key])
            result[key] = str(loc if loc.is_absolute() else file.parent / loc)
    ret = result.get("retrieval", {})
    if ret.get("qdrant_path"):
        loc = Path(ret["qdrant_path"])
        ret["qdrant_path"] = str(loc if loc.is_absolute() else file.parent / loc)
    return result


def passages(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Chưa có passages.jsonl: {p}. Chạy 'rag-tmu ingest' trước.")
    items = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [p["passage_id"] for p in items]
    if len(ids) != len(set(ids)):
        raise ValueError("passages.jsonl chứa passage_id trùng lặp")
    return items
