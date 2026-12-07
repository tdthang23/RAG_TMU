"""E0–E3 configurations of ONE shared RAG pipeline; no duplicated model code."""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class Experiment:
    name: str
    applicability: bool
    verification: bool


MODES = {
    "E0": Experiment("E0", False, False),
    "E1": Experiment("E1", True, False),
    "E2": Experiment("E2", False, True),
    "E3": Experiment("E3", True, True),
}


class Runner:
    def __init__(self, retriever, llm, top_k: int = 5, candidate_k: int = 30):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.candidate_k = candidate_k

    def run(self, question: str, mode: str = "E3") -> dict:
        if mode not in MODES:
            raise ValueError(f"Mode không hợp lệ: {mode}; chọn E0, E1, E2, E3")
        spec = MODES[mode]
        start = perf_counter()
        candidates = self.retriever.retrieve(question, self.candidate_k)
        if spec.applicability:
            from .applicability import rerank
            candidates = rerank(candidates, question)
        evidence = candidates[:self.top_k]
        generated = self.llm.ask_with_evidence(question, evidence)
        report = None
        verification_tokens = 0
        final = generated.text
        if spec.verification and generated.finish_reason != "no_evidence":
            report, judged = self.llm.verify_answer(question, generated.text, evidence)
            verification_tokens = judged.total_tokens
            if report["label"] != "Supported":
                final = "Chưa đủ bằng chứng để xác nhận toàn bộ câu trả lời. Vui lòng đối chiếu văn bản nguồn."
        return {
            "mode": mode, "question": question, "answer": final,
            "draft_answer": generated.text,
            "evidence_ids": [p["passage_id"] for p in evidence],
            "sources": [{"passage_id": p["passage_id"], "source_file": p.get("source_file"),
                         "source_locator": p.get("source_locator", [])} for p in evidence],
            "verification": report, "model": getattr(generated, "model", getattr(self.llm, "model", None)),
            "tokens": generated.total_tokens + verification_tokens,
            "latency_sec": round(perf_counter() - start, 3),
        }
