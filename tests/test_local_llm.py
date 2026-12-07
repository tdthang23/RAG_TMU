"""Qwen3.5-4B Ollama tests: fully offline; never download weights or call HTTP."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests

from rag_tmu.llm import QwenLocalClient, format_evidence


def sample():
    return [{"passage_id": "P001", "source_file": "demo.pdf", "source_locator": [{"page": 1}], "text": "Hiệu lực kể từ ngày ký."}]


class FakeResponse:
    def __init__(self, data, status=200, text=""):
        self.data = data
        self.status_code = status
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(response=self)

    def json(self):
        return self.data


class FakeSession:
    def __init__(self, content: str = "ok", *, result_data=None, models=None):
        self.calls = []
        self.content = content
        self.result_data = result_data
        self.models = models if models is not None else ["qwen3.5:4b-q4_K_M"]

    def post(self, url, *, json, timeout):
        self.calls.append(("POST", url, json, timeout))
        data = self.result_data or {
            "model": "qwen3.5:4b-q4_K_M",
            "message": {"role": "assistant", "content": self.content},
            "done_reason": "stop",
            "prompt_eval_count": 40,
            "eval_count": 18,
        }
        return FakeResponse(data)

    def get(self, url, *, timeout):
        self.calls.append(("GET", url, None, timeout))
        return FakeResponse({"models": [{"name": m} for m in self.models]})


def test_format_evidence():
    assert "P001" in format_evidence(sample())
    assert "demo.pdf" in format_evidence(sample())


def test_generator_uses_local_native_chat_and_token_counts(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    session = FakeSession("Hiệu lực kể từ ngày ký. [P001]")
    llm = QwenLocalClient(session=session)
    result = llm.ask_with_evidence("Hiệu lực?", sample())
    assert result.total_tokens == 58
    assert result.model == "qwen3.5:4b-q4_K_M"
    assert "[P001]" in result.text
    method, url, payload, timeout = session.calls[0]
    assert method == "POST" and url == "http://127.0.0.1:11434/api/chat"
    assert payload["model"] == "qwen3.5:4b-q4_K_M"
    assert payload["think"] is False and payload["stream"] is False
    assert payload["options"]["temperature"] == 0
    assert payload["options"]["num_ctx"] == 8192
    assert payload["options"]["num_predict"] == 900
    assert "format" not in payload


def test_verify_claim_structured_output_and_validation():
    session = FakeSession(json.dumps({"label": "Supported", "evidence_ids": ["P001"], "reason": "Có bằng chứng"}))
    llm = QwenLocalClient(session=session)
    verdict, result = llm.verify_claim("Hiệu lực?", "Hiệu lực kể từ ngày ký", sample())
    assert verdict["label"] == "Supported"
    assert result.prompt_tokens == 40
    schema = session.calls[0][2]["format"]
    assert schema["properties"]["label"]["enum"] == ["Supported", "Not sufficiently supported"]
    assert "unsupported_claims" not in schema["properties"]
    assert session.calls[0][2]["options"]["num_predict"] == 650


def test_answer_verifier_json_schema_and_ids():
    session = FakeSession(json.dumps({"label": "Supported", "evidence_ids": ["P001"], "unsupported_claims": [], "reason": "Đúng"}))
    llm = QwenLocalClient(session=session)
    verdict, result = llm.verify_answer("Hiệu lực?", "Hiệu lực kể từ ngày ký. [P001]", sample())
    assert verdict["evidence_ids"] == ["P001"]
    assert result.total_tokens == 58
    assert "unsupported_claims" in session.calls[0][2]["format"]["required"]


def test_verifier_rejects_hallucinated_evidence_id():
    session = FakeSession(json.dumps({"label": "Supported", "evidence_ids": ["FAKE"], "unsupported_claims": [], "reason": "Đúng"}))
    llm = QwenLocalClient(session=session)
    with pytest.raises(ValueError, match="evidence_ids"):
        llm.verify_answer("Hiệu lực?", "Từ ngày ký", sample())


def test_verifier_rejects_invalid_json():
    llm = QwenLocalClient(session=FakeSession("{invalid"))
    with pytest.raises(ValueError, match="JSON"):
        llm.verify_claim("Hiệu lực?", "Từ ngày ký", sample())


def test_no_evidence_does_not_call_ollama():
    session = FakeSession("không được gọi")
    llm = QwenLocalClient(session=session)
    assert llm.ask_with_evidence("Hiệu lực?", []).finish_reason == "no_evidence"
    verdict, result = llm.verify_answer("Hiệu lực?", "Câu trả lời", [])
    assert verdict["label"] == "Not sufficiently supported"
    assert result.total_tokens == 0 and session.calls == []


def test_check_connection_model_installed():
    session = FakeSession()
    llm = QwenLocalClient(session=session)
    info = llm.check_connection()
    assert info["installed"] is True
    assert session.calls[0][1] == "http://127.0.0.1:11434/api/tags"


def test_check_connection_model_missing():
    llm = QwenLocalClient(session=FakeSession(models=["other:latest"]))
    assert llm.check_connection()["installed"] is False


def test_connection_error_message():
    class OfflineSession(FakeSession):
        def post(self, url, *, json, timeout):
            raise requests.exceptions.ConnectionError()

    llm = QwenLocalClient(session=OfflineSession())
    with pytest.raises(RuntimeError, match="ollama serve"):
        llm.ask_with_evidence("Hiệu lực?", sample())


def test_missing_model_error_message():
    class MissingModel(FakeSession):
        def post(self, url, *, json, timeout):
            return FakeResponse({}, status=404, text="model not found")

    llm = QwenLocalClient(session=MissingModel())
    with pytest.raises(RuntimeError, match="ollama pull"):
        llm.ask_with_evidence("Hiệu lực?", sample())


def test_old_cloud_api_configuration_is_not_required(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    session = FakeSession("Local only")
    llm = QwenLocalClient(session=session)
    assert llm.ask_with_evidence("Hiệu lực?", sample()).text == "Local only"


def test_configuration_has_local_model():
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["llm"]["model"] == "qwen3.5:4b-q4_K_M"
    assert cfg["llm"]["think"] is False


def test_doctor_cli_uses_local_ollama_without_vector_index(monkeypatch, capsys):
    from rag_tmu.cli import main

    def fake_get(self, url, *, timeout):
        assert url == "http://127.0.0.1:11434/api/tags"
        return FakeResponse({"models": [{"name": "qwen3.5:4b-q4_K_M"}]})

    monkeypatch.setattr(requests.Session, "get", fake_get)
    cfg = Path(__file__).resolve().parents[1] / "config.yaml"
    assert main(["doctor", "--config", str(cfg)]) == 0
    assert '"installed": true' in capsys.readouterr().out


def test_doctor_cli_reports_missing_local_model(monkeypatch, capsys):
    from rag_tmu.cli import main

    monkeypatch.setattr(
        requests.Session, "get", lambda self, url, *, timeout: FakeResponse({"models": []})
    )
    cfg = Path(__file__).resolve().parents[1] / "config.yaml"
    assert main(["doctor", "--config", str(cfg)]) == 1
    assert "ollama pull qwen3.5:4b-q4_K_M" in capsys.readouterr().out
