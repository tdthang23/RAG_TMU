"""Module A: applicability-aware filtering and transparent metadata boosting."""
from __future__ import annotations
import re
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class QueryContext:
    cohort: str | None = None
    program: str | None = None
    as_of: date | None = None
    academic_year: str | None = None


def analyze_question(question: str) -> QueryContext:
    cohort = re.search(r"(?:\bK\s*|kh(?:óa|oá|oa)\s+)(\d{2,3})\b", question, re.I)
    program = "chinh_quy" if re.search(r"ch[ií]nh\s+quy", question, re.I) else None
    temporal = re.search(r"\b(20\d{2})[-–](20\d{2})\b", question)
    as_of = re.search(r"\b(20\d{2})-(\d{2})-(\d{2})\b", question)
    parsed = None
    if as_of:
        try:
            parsed = date(int(as_of[1]), int(as_of[2]), int(as_of[3]))
        except ValueError:
            pass
    return QueryContext(cohort=f"K{cohort[1]}" if cohort else None,
                        program=program, as_of=parsed,
                        academic_year=f"{temporal[1]}-{temporal[2]}" if temporal else None)


def _date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None


def rerank(candidates: list[dict], question: str) -> list[dict]:
    """Exclude only verified conflicts. Missing metadata => UNKNOWN, not false."""
    ctx = analyze_question(question)
    ranked = []
    for p in candidates:
        m = p.get("metadata") or {}
        verified = m.get("verification_status") == "verified"
        bonus = 0.0
        if verified:
            cohorts = m.get("applicable_cohorts") or []
            if ctx.cohort and cohorts:
                if ctx.cohort not in cohorts:
                    continue
                bonus += .012
            programs = m.get("applicable_programs") or []
            if ctx.program and programs:
                if ctx.program not in programs:
                    continue
                bonus += .006
            if ctx.as_of:
                start, end = _date(m.get("effective_from")), _date(m.get("effective_to"))
                if (start and ctx.as_of < start) or (end and ctx.as_of > end):
                    continue
                if start or end:
                    bonus += .006
            ay = m.get("effective_academic_year")
            if ctx.academic_year and ay and re.fullmatch(r"\d{4}-\d{4}", str(ay)):
                if int(ctx.academic_year[:4]) < int(ay[:4]):
                    continue
                bonus += .003
        ranked.append({**p, "applicability_score": bonus,
                       "final_retrieval_score": float(p.get("retrieval_score", 0)) + bonus})
    return sorted(ranked, key=lambda p: (-p["final_retrieval_score"], p["passage_id"]))
