"""Offline tests: do not call or charge Alibaba API."""
from types import SimpleNamespace
from rag_tmu.llm import QwenClient, format_evidence


class MockCompletions:
    def __init__(self, output):
        self.output = output
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            model="qwen3.5-flash",
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.output), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=40, completion_tokens=18, total_tokens=58),
        )


def sample():
    return [{"passage_id": "P001", "source_file": "demo.pdf", "source_locator": [{"page": 1}], "text": "Hiệu lực kể từ ngày ký."}]


def test_format_evidence():
    assert "P001" in format_evidence(sample())
    assert "demo.pdf" in format_evidence(sample())


def test_generator_mock():
    api = MockCompletions("Hiệu lực kể từ ngày ký. [P001]")
    qwen = QwenClient(client=SimpleNamespace(chat=SimpleNamespace(completions=api)))
    result = qwen.ask_with_evidence("Hiệu lực?", sample())
    assert "[P001]" in result.text
    assert result.total_tokens == 58
    assert api.kwargs["extra_body"] == {"enable_thinking": False}
    assert api.kwargs["model"] == "qwen3.5-flash"


def test_verify_mock():
    api = MockCompletions('{"label":"Supported","evidence_ids":["P001"],"reason":"Có bằng chứng"}')
    qwen = QwenClient(client=SimpleNamespace(chat=SimpleNamespace(completions=api)))
    label, result = qwen.verify_claim("Hiệu lực?", "Có hiệu lực kể từ ngày ký", sample())
    assert label["label"] == "Supported"
    assert label["evidence_ids"] == ["P001"]
    assert api.kwargs["response_format"] == {"type": "json_object"}
    assert result.prompt_tokens == 40


def test_no_evidence_no_call():
    api = MockCompletions("should not call")
    qwen = QwenClient(client=SimpleNamespace(chat=SimpleNamespace(completions=api)))
    result = qwen.ask_with_evidence("Hiệu lực?", [])
    assert result.finish_reason == "no_evidence"
    assert api.kwargs is None


def test_answer_level_verifier_mock():
    api = MockCompletions('{"label":"Supported","evidence_ids":["P001"],"unsupported_claims":[],"reason":"Bằng chứng khớp"}')
    qwen = QwenClient(client=SimpleNamespace(chat=SimpleNamespace(completions=api)))
    verdict, result = qwen.verify_answer("Hiệu lực?", "Hiệu lực kể từ ngày ký. [P001]", sample())
    assert verdict["label"] == "Supported"
    assert verdict["evidence_ids"] == ["P001"]
    assert result.total_tokens == 58


def test_answer_level_verifier_rejects_fake_source_id():
    api = MockCompletions('{"label":"Supported","evidence_ids":["FAKE"],"unsupported_claims":[],"reason":"Bằng chứng khớp"}')
    qwen = QwenClient(client=SimpleNamespace(chat=SimpleNamespace(completions=api)))
    import pytest
    with pytest.raises(ValueError, match="evidence_ids"):
        qwen.verify_answer("Hiệu lực?", "Hiệu lực kể từ ngày ký", sample())
