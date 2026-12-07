"""Offline ablations: no model weights, GPU, Qdrant or paid API required."""
import json
from types import SimpleNamespace

import pytest
from rag_tmu.applicability import analyze_question, rerank
from rag_tmu.evaluation import evaluate
from rag_tmu.experiments import MODES, Runner
from rag_tmu.retrieval import BM25, HybridRetriever


def sample():
    return [
        {"passage_id": "P59", "text": "Quy định ngoại ngữ dành cho khóa 59", "metadata": {"verification_status": "verified", "applicable_cohorts": ["K59"]}, "retrieval_score": .04, "source_file": "a.pdf"},
        {"passage_id": "P60", "text": "Quy định ngoại ngữ dành cho khóa 60", "metadata": {"verification_status": "verified", "applicable_cohorts": ["K60"]}, "retrieval_score": .035, "source_file": "b.pdf"},
        {"passage_id": "PU", "text": "Quy định ngoại ngữ", "metadata": {"verification_status": "unverified", "applicable_cohorts": []}, "retrieval_score": .03, "source_file": "c.pdf"},
    ]


class Retriever:
    def retrieve(self, question, limit):
        return sample()[:limit]


class MockLLM:
    def ask_with_evidence(self, question, evidence):
        return SimpleNamespace(text="Câu trả lời thử. [P60]", total_tokens=100, finish_reason="stop")

    def verify_answer(self, question, answer, evidence):
        supported = all(p["passage_id"] != "P59" for p in evidence)
        label = "Supported" if supported else "Not sufficiently supported"
        return ({"label": label, "evidence_ids": [], "unsupported_claims": [] if supported else ["claim"], "reason": "mock"},
                SimpleNamespace(total_tokens=50))


def test_query_cohort_variants():
    for query in ["khóa 60", "khoá 60", "khoa 60", "K60"]:
        assert analyze_question(query).cohort == "K60"


def test_applicability_unknown_not_dropped():
    ranked = rerank(sample(), "Quy định áp dụng cho khóa 60?")
    assert [x["passage_id"] for x in ranked] == ["P60", "PU"]
    assert ranked[0]["applicability_score"] > 0


def test_bm25_sorts_relevance():
    bm = BM25(["xin chào trường học", "học phí học phí", "ngôn ngữ"])
    assert bm.search("học phí", 3)[0][0] == 1


def test_four_experiments_are_distinct():
    assert {(x.applicability, x.verification) for x in MODES.values()} == {
        (False, False), (True, False), (False, True), (True, True)
    }
    runner = Runner(Retriever(), MockLLM(), top_k=2, candidate_k=3)
    e0 = runner.run("Khóa 60 quy định ngoại ngữ?", "E0")
    e1 = runner.run("Khóa 60 quy định ngoại ngữ?", "E1")
    e2 = runner.run("Khóa 60 quy định ngoại ngữ?", "E2")
    e3 = runner.run("Khóa 60 quy định ngoại ngữ?", "E3")
    assert e0["evidence_ids"] == ["P59", "P60"]
    assert e1["evidence_ids"] == ["P60", "PU"]
    assert e0["verification"] is None
    assert e1["verification"] is None
    assert e2["verification"]["label"] == "Not sufficiently supported"
    assert "Chưa đủ bằng chứng" in e2["answer"]
    assert e3["verification"]["label"] == "Supported"
    assert e3["answer"] == "Câu trả lời thử. [P60]"
    assert e0["tokens"] == 100 and e3["tokens"] == 150


def test_eval_gold_evidence_not_leaked(tmp_path):
    dataset = tmp_path / "qa.jsonl"
    dataset.write_text(json.dumps({"qa_id": "qa01", "question": "Khóa 60 quy định ngoại ngữ?", "gold_passage_ids": ["P60"]}, ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "predictions.jsonl"
    report = evaluate(Runner(Retriever(), MockLLM(), top_k=2, candidate_k=3), dataset, output)
    lines = [json.loads(l) for l in output.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 4
    assert {l["mode"] for l in lines} == set(MODES)
    assert report["E3"]["mean_evidence_recall_at_k"] == 1.0
    assert all("gold_passage_ids" not in line for line in lines)


class FakeEncoder:
    def encode(self, texts, batch_size=4):
        return [[1.0, 0.0] if "học" in s else [0.0, 1.0] for s in texts]


class FakeDB:
    def __init__(self):
        self.ids = []

    def create(self, vectors, ids):
        self.ids = ids
        assert all(len(v) == 2 for v in vectors)

    def search(self, vector, limit):
        return self.ids[:limit]


def test_hybrid_rrf_and_index_mock(tmp_path):
    from rag_tmu.retrieval import index_corpus
    data = [{"passage_id": "A", "text": "học phí"}, {"passage_id": "B", "text": "thời khóa biểu"}]
    raw = tmp_path / "passages.jsonl"
    raw.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in data), encoding="utf8")
    c = {"retrieval": {"model": "fake", "qdrant_path": str(tmp_path / "index" / "qdrant"), "collection": "test", "candidate_k": 2, "sparse_k": 2, "dense_k": 2, "rrf_k": 60}}
    db = FakeDB()
    manifest = index_corpus(data, c, raw, encoder=FakeEncoder(), store=db)
    assert manifest["passages"] == 2
    ret = HybridRetriever(data, c, encoder=FakeEncoder(), store=db)
    found = ret.retrieve("học phí")
    assert [x["passage_id"] for x in found] == ["A", "B"]
    assert found[0]["retrieval_score"] > found[1]["retrieval_score"]
