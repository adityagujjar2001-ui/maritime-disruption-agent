"""Runs the LangChain agent, verifies its draft, and falls back to the template when the draft cannot be verified."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from config.settings import get_secret
from src.agent.llm_provider import LLMNotConfigured, get_chat_model, provider_name
from src.agent.prompts import REPAIR, SYSTEM_PROMPT, TASK
from src.agent.template import template_report
from src.agent.tools import build_tools
from src.agent.validation import validate_report
from src.schemas.report import SituationReport


@dataclass
class ReportResult:
    report: SituationReport
    author: str                                  # "llm" or "template"
    note: str = ""
    rejected_problems: list[str] = field(default_factory=list)


def _run_agent(model: Any, bundle: dict[str, Any]):
    """Returns a callable(messages) -> (report, messages) around one tool-calling agent."""
    from langchain.agents import create_agent
    from langchain.agents.structured_output import ToolStrategy

    agent = create_agent(model, tools=build_tools(bundle), system_prompt=SYSTEM_PROMPT, response_format=ToolStrategy(SituationReport))

    def call(messages: list) -> tuple[SituationReport, list]:
        out = agent.invoke({"messages": messages}, config={"recursion_limit": 30})
        if out.get("structured_response") is None:
            raise ValueError("the model returned no structured report")
        return out["structured_response"], out["messages"]
    return call


def _run_direct(model: Any, bundle: dict[str, Any]):
    """For small local models that call tools unreliably: everything the tools would return goes into the prompt."""
    structured = model.with_structured_output(SituationReport)
    context = "\n\n".join(f"## {t.name}\n{t.invoke({})}" for t in build_tools(bundle))

    def call(messages: list) -> tuple[SituationReport, list]:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT + "\n\nThe tools have already been called. Their results:\n\n" + context}] + messages
        rep = structured.invoke(msgs)
        rep = rep if isinstance(rep, SituationReport) else SituationReport.model_validate(rep)
        return rep, messages + [{"role": "assistant", "content": json.dumps(rep.model_dump())}]
    return call


def generate_report(bundle: dict[str, Any], model: Any | None = None, mode: str | None = None) -> ReportResult:
    fallback = template_report(bundle)
    try:
        model = model or get_chat_model()
    except LLMNotConfigured as exc:
        return ReportResult(fallback, "template", str(exc))
    mode = (mode or get_secret("REPORT_MODE", "agent") or "agent").lower()
    try:
        run = (_run_direct if mode == "direct" else _run_agent)(model, bundle)
        w = bundle["risk_window"]
        report, messages = run([{"role": "user", "content": TASK.format(portname=bundle["chokepoint"]["portname"], start=w["start"], end=w["end"])}])
        problems = validate_report(report, bundle)
        if problems:
            repair = REPAIR.format(problems="\n".join(f"- {p}" for p in problems[:20]))
            report, _ = run(messages + [{"role": "user", "content": repair}])
            problems = validate_report(report, bundle)
        if problems:
            return ReportResult(fallback, "template", "The model's draft had claims that could not be traced to the data, so it was not used.", problems)
        return ReportResult(report, "llm", f"Written by {provider_name()} and checked against the evidence.")
    except Exception as exc:                     # offline Ollama, exhausted quota, unparsable output
        return ReportResult(fallback, "template", f"The language model could not be used ({type(exc).__name__}).")
