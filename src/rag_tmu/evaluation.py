"""Offline evaluation runner: gold evidence is NEVER passed to model."""
import json
from pathlib import Path
from .experiments import MODES


def evaluate(runner, dataset: str | Path, output: str | Path, modes=None) -> dict:
    dataset, output = Path(dataset), Path(output)
    if not dataset.exists():
        raise FileNotFoundError(dataset)
    modes = modes or list(MODES)
    records = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError("QA dataset rỗng")
    output.parent.mkdir(parents=True, exist_ok=True)
    recalls = {mode: [] for mode in modes}
    counts = {mode: 0 for mode in modes}
    with output.open("w", encoding="utf-8") as f:
        for n, record in enumerate(records):
            q = record["question"]
            gold_ids = set(record.get("gold_passage_ids") or [])
            for mode in modes:
                result = runner.run(q, mode)
                result["qa_id"] = record.get("qa_id", n)
                if gold_ids:
                    # Passage recall for the *retrieved* evidence, not answer correctness.
                    value = len(gold_ids.intersection(result["evidence_ids"])) / len(gold_ids)
                    result["evidence_recall_at_k"] = value
                    recalls[mode].append(value)
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                counts[mode] += 1
    return {mode: {"queries": counts[mode],
                   "mean_evidence_recall_at_k": (round(sum(recalls[mode])/len(recalls[mode]),4) if recalls[mode] else None)}
            for mode in modes}
