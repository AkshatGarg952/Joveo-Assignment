from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from statistics import median
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send, interrupt
from pydantic import BaseModel, Field

from .jobs_api import search_jobs
from .schemas import HiringRequest, Insight, JobPosting, MarketAnalysis, MarketBrief, SearchPlan, SkillFinding

load_dotenv()


def merge_postings(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge search pages by provider ID while retaining the newest returned record."""
    merged = {str(row.get("id")): row for row in old if row.get("id")}
    merged.update({str(row.get("id")): row for row in new if row.get("id")})
    return list(merged.values())


def merge_batch_results(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = {int(row["batch_index"]): row for row in old}
    results.update({int(row["batch_index"]): row for row in new})
    return [results[index] for index in sorted(results)]


class ScoutState(TypedDict, total=False):
    user_id: str
    request: dict[str, Any]
    questions: list[str]
    clarifying_answers: dict[str, str]
    search_plan: dict[str, Any]
    plan_approved: bool
    postings: Annotated[list[dict[str, Any]], merge_postings]
    batch_postings: list[dict[str, Any]]
    batch_index: int
    batch_results: Annotated[list[dict[str, Any]], merge_batch_results]
    search_attempts: int
    search_warnings: list[str]
    analysis_warnings: list[str]
    analysis: dict[str, Any]
    brief: dict[str, Any]
    markdown: str


class BatchSkills(BaseModel):
    skills_by_posting: list[list[str]] = Field(description="One extracted skill list per posting, in input order.")


def _structured_call(schema: type[BaseModel], messages: list[Any], retries: int = 1) -> BaseModel:
    """Retry structured model output with explicit correction guidance."""
    model = _model().with_structured_output(schema)
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        attempt_messages = messages
        if attempt:
            attempt_messages = [*messages, SystemMessage(content=f"Your previous response was invalid ({last_error}). Return only a valid response matching the requested schema. This is correction attempt {attempt} of {retries}.")]
        try:
            return model.invoke(attempt_messages)
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Structured {schema.__name__} output failed after {retries + 1} attempts: {last_error}") from last_error


def _model() -> Any:
    """Build the configured provider while keeping tools and Pydantic schemas portable."""
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    timeout = float(os.getenv("LLM_TIMEOUT", "45"))
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("LLM_PROVIDER=openai requires OPENAI_API_KEY in .env.")
        kwargs: dict[str, Any] = {
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "api_key": api_key,
            "temperature": 0,
            "timeout": timeout,
            "max_retries": 0,
        }
        if os.getenv("OPENAI_BASE_URL"):
            kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]
        return ChatOpenAI(**kwargs)
    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("LLM_PROVIDER=gemini requires GEMINI_API_KEY in .env.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
            api_key=api_key,
            timeout=timeout,
            max_retries=0,
        )
    raise RuntimeError(f"Unsupported LLM_PROVIDER={provider!r}; choose 'openai' or 'gemini'.")


def missing_runtime_configuration() -> list[str]:
    """Return required environment variable names without exposing secret values."""
    missing: list[str] = []
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY (or choose Gemini and set GEMINI_API_KEY)")
    elif provider == "gemini" and not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        missing.append("GEMINI_API_KEY")
    elif provider not in {"openai", "gemini"}:
        missing.append("LLM_PROVIDER must be 'openai' or 'gemini'")
    for name in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        if not os.getenv(name):
            missing.append(name)
    return missing


def intake(state: ScoutState, *, store: BaseStore) -> dict[str, Any]:
    request = HiringRequest.model_validate(state["request"])
    user_id = state.get("user_id", "default")
    profile = store.get(("talent_scout", "users", user_id, "preferences"), "profile")
    remembered_currency = profile.value.get("currency") if profile else None
    request = request.model_copy(update={"currency": request.currency or remembered_currency or os.getenv("DEFAULT_CURRENCY", "USD")})
    questions: list[str] = []
    if request.role.lower().strip() in {"engineer", "developer", "analyst", "designer", "manager", "specialist", "consultant"}:
        questions.append(f"What kind of {request.role} do you mean (for example, software, civil, or mechanical)?")
    if request.location.lower().strip() in {"texas", "california", "new york", "india", "usa", "united states", "uk"}:
        questions.append(f"Should I search all of {request.location}, or a particular city/metro area?")
    return {"request": request.model_dump(), "questions": questions, "user_id": user_id}


def clarify(state: ScoutState) -> dict[str, Any]:
    answers = interrupt({"kind": "clarification", "questions": state.get("questions", [])})
    if isinstance(answers, str):
        answers = {"details": answers}
    request = dict(state["request"])
    for key in ("role", "location", "seniority", "work_arrangement", "currency", "extra_details"):
        if answers.get(key):
            request[key] = answers[key]
    if answers.get("details"):
        request["extra_details"] = "; ".join(filter(None, [request.get("extra_details"), answers["details"]]))
    return {"request": HiringRequest.model_validate(request).model_dump(), "clarifying_answers": answers}


def plan_search(state: ScoutState) -> dict[str, Any]:
    request = HiringRequest.model_validate(state["request"])
    messages = [
        SystemMessage(content="Create an Adzuna search plan. Use closely related title variants, preserve the requested location and return its ISO 2-letter Adzuna country code. Default to 30 days and 30 postings."),
        HumanMessage(content=request.model_dump_json()),
    ]
    warnings: list[str] = []
    try:
        plan = _structured_call(SearchPlan, messages)
    except Exception as exc:
        # Deterministic fallback keeps the workflow usable and marks uncertainty in the brief.
        country = _country_for_location(request.location)
        plan = SearchPlan(titles=[request.role], location=request.location, country_code=country,
                          days_back=30, target_postings=int(os.getenv("TARGET_POSTINGS", "30")),
                          rationale="Fallback plan from the user's request because structured model planning failed.")
        warnings.append(f"Search plan model fallback used: {exc}")
    return {"search_plan": plan.model_dump(), "search_attempts": 0, "postings": [], "search_warnings": warnings}


def _country_for_location(location: str) -> str:
    text = location.casefold()
    mapping = {"india": "in", "united states": "us", "usa": "us", "texas": "us", "california": "us",
               "canada": "ca", "united kingdom": "gb", " uk": "gb", "australia": "au", "singapore": "sg",
               "bengaluru": "in", "bangalore": "in", "toronto": "ca", "london": "gb", "sydney": "au"}
    for token, code in mapping.items():
        if token in text:
            return code
    return os.getenv("DEFAULT_COUNTRY", "us").lower()


def approve_plan(state: ScoutState) -> dict[str, Any]:
    plan = SearchPlan.model_validate(state["search_plan"])
    decision = interrupt({"kind": "search_plan_approval", "plan": plan.model_dump()})
    if isinstance(decision, str):
        decision = {"action": decision}
    action = decision.get("action", "approve")
    if action == "edit":
        updates = {key: value for key, value in decision.get("plan", {}).items() if key in SearchPlan.model_fields}
        plan = SearchPlan.model_validate({**plan.model_dump(), **updates})
    if not plan.titles:
        raise ValueError("A search plan must contain at least one title.")
    return {"search_plan": plan.model_dump(), "plan_approved": True}


def fetch_with_tool(state: ScoutState) -> dict[str, Any]:
    plan = SearchPlan.model_validate(state["search_plan"])
    attempt = state.get("search_attempts", 0) + 1
    messages = [
        SystemMessage(content="You operate the search API. Call search_jobs exactly once using the plan. On retries, modestly broaden title or date scope without changing the occupation."),
        HumanMessage(content=json.dumps({"plan": plan.model_dump(), "attempt": attempt, "previous_count": len(state.get("postings", []))})),
    ]
    postings: list[dict[str, Any]] = []
    warnings = list(state.get("search_warnings", []))
    response = None
    for tool_attempt in range(2):
        try:
            response = _model().bind_tools([search_jobs]).invoke(messages)
            if response.tool_calls:
                break
            warnings.append("The model returned no jobs tool call; retrying the tool decision once.")
            messages = [*messages, SystemMessage(content="Your last response did not call the tool. Call search_jobs now with valid arguments.")]
        except Exception as exc:
            warnings.append(f"Tool-call model attempt {tool_attempt + 1} failed: {exc}")
            messages = [*messages, SystemMessage(content="Retry once and return a valid search_jobs tool call.")]
    if response is None or not response.tool_calls:
        warnings.append("No jobs tool call was produced after retry.")
        return {"postings": [], "search_attempts": attempt, "search_warnings": warnings}
    for call in response.tool_calls[:2]:
        try:
            result = search_jobs.invoke(call["args"])
            postings.extend(result if isinstance(result, list) else [])
        except Exception as exc:
            warnings.append(f"Jobs search failed: {exc}")
    return {"postings": postings, "search_attempts": attempt, "search_warnings": warnings}


def deduplicate(state: ScoutState) -> dict[str, Any]:
    unique: dict[str, dict[str, Any]] = {}
    for row in state.get("postings", []):
        try:
            posting = JobPosting.model_validate(row)
            unique[posting.id] = posting.model_dump()
        except Exception:
            continue
    return {"postings": list(unique.values())}


def enough_postings(state: ScoutState) -> str:
    if len(state.get("postings", [])) >= int(os.getenv("MIN_POSTINGS", "8")):
        return "analyze"
    retries = min(2, max(0, int(os.getenv("MAX_SEARCH_RETRIES", "2"))))
    return "broaden" if state.get("search_attempts", 0) <= retries else "analyze"


def route_analysis(state: ScoutState):
    destination = enough_postings(state)
    if destination == "broaden":
        return "broaden"
    postings = state.get("postings", [])
    if len(postings) > 200:
        return [Send("analyze_batch", {"batch_postings": postings[i : i + 25], "batch_index": i // 25})
                for i in range(0, min(len(postings), 1000), 25)]
    return "analyze"


def broaden_search(state: ScoutState) -> dict[str, Any]:
    plan = SearchPlan.model_validate(state["search_plan"])
    plan.titles = list(dict.fromkeys(plan.titles + [f"{plan.titles[0]} jobs"]))[:8]
    plan.days_back = min(365, max(plan.days_back, 90))
    plan.target_postings = min(100, plan.target_postings + 20)
    return {"search_plan": plan.model_dump()}


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    index = (len(values) - 1) * fraction
    low, high = int(index), min(int(index) + 1, len(values) - 1)
    return round(values[low] + (values[high] - values[low]) * (index - low), 2)


def _is_recent(value: str | None, now: datetime) -> bool:
    if not value:
        return False
    try:
        return (now - datetime.fromisoformat(value.replace("Z", "+00:00"))).days <= 30
    except ValueError:
        return False


def _extract_batch(postings: list[JobPosting]) -> list[list[str]]:
    if not postings:
        return []
    data = [{"title": p.title, "description": p.description[:5000]} for p in postings]
    messages = [
        SystemMessage(content="Extract only explicit skills, tools, credentials, and technologies. Return one list per posting in input order. Merge spelling variants such as Postgres/PostgreSQL. Do not infer unstated skills."),
        HumanMessage(content=json.dumps(data)),
    ]
    output = _structured_call(BatchSkills, messages)
    return output.skills_by_posting[: len(postings)]


def analyze_batch(state: ScoutState) -> dict[str, Any]:
    postings = [JobPosting.model_validate(p) for p in state.get("batch_postings", [])]
    try:
        extracted = _extract_batch(postings)
        result = {"batch_index": state["batch_index"], "skills_by_posting": {
            posting.id: list({re.sub(r"\s+", " ", skill.strip()).casefold(): skill.strip()
                              for skill in skills if skill.strip()}.values())
            for posting, skills in zip(postings, extracted)
        }, "warning": None}
    except Exception as exc:
        result = {"batch_index": state["batch_index"], "skills_by_posting": {},
                  "warning": f"Batch {state['batch_index'] + 1} extraction failed: {exc}"}
    return {"batch_results": [result]}


def analyze_market(state: ScoutState) -> dict[str, Any]:
    postings = [JobPosting.model_validate(p) for p in state.get("postings", [])][:1000]
    request = HiringRequest.model_validate(state["request"])
    counter: Counter[str] = Counter()
    warnings = list(state.get("search_warnings", []))
    batch_results = state.get("batch_results", [])
    if batch_results:
        extracted_by_id: dict[str, list[str]] = {}
        for result in batch_results:
            extracted_by_id.update(result.get("skills_by_posting", {}))
            if result.get("warning"):
                warnings.append(result["warning"])
        for posting in postings:
            counter.update(extracted_by_id.get(posting.id, []))
    else:
        for start in range(0, len(postings), 25):
            try:
                batch = postings[start : start + 25]
                for posting, skills in zip(batch, _extract_batch(batch)):
                    normalized = {re.sub(r"\s+", " ", skill.strip()).casefold(): skill.strip() for skill in skills if skill.strip()}
                    counter.update(normalized.values())
            except Exception as exc:
                warnings.append(f"Skill extraction failed for batch {start // 25 + 1}: {exc}")

    salary_rows = [p for p in postings if p.salary_min is not None or p.salary_max is not None]
    midpoints = sorted(
        (float(p.salary_min) + float(p.salary_max)) / 2
        if p.salary_min is not None and p.salary_max is not None
        else float(p.salary_min if p.salary_min is not None else p.salary_max)
        for p in salary_rows
    )
    salary_lows = [float(p.salary_min) for p in salary_rows if p.salary_min is not None]
    salary_highs = [float(p.salary_max) for p in salary_rows if p.salary_max is not None]
    periods = {p.salary_period for p in salary_rows if p.salary_period}
    period = next(iter(periods)) if len(periods) == 1 else ("mixed" if periods else "unknown")
    employers = Counter(p.company for p in postings if p.company)
    recent = sum(_is_recent(p.created, datetime.now(timezone.utc)) for p in postings)
    skills = [SkillFinding(skill=skill, posting_count=count, share=count / len(postings) if postings else 0) for skill, count in counter.most_common(20)]
    salary_currency = Counter(p.currency for p in salary_rows if p.currency)
    report_currency = salary_currency.most_common(1)[0][0] if salary_currency else request.currency
    if len(salary_currency) > 1:
        period = "mixed"
    analysis = MarketAnalysis(
        relevant_postings=len(postings), recent_postings_30d=recent,
        top_employers=[{"employer": name, "count": count} for name, count in employers.most_common(10)],
        compensation={"currency": report_currency, "period": period, "min": min(salary_lows) if salary_lows else None,
            "median": median(midpoints) if midpoints else None, "middle_50_low": _percentile(midpoints, .25),
            "middle_50_high": _percentile(midpoints, .75), "max": max(salary_highs) if salary_highs else None,
            "disclosed_count": len(salary_rows), "disclosed_share": len(salary_rows) / len(postings) if postings else 0},
        skills=skills, analysis_notes=["Skill counts are based on LLM extraction from posting text and deduplicated within each posting."],
    )
    return {"analysis": analysis.model_dump(), "analysis_warnings": warnings}


def write_brief(state: ScoutState, *, store: BaseStore) -> dict[str, Any]:
    request = HiringRequest.model_validate(state["request"])
    analysis = MarketAnalysis.model_validate(state["analysis"])
    count, pay = analysis.relevant_postings, analysis.compensation
    skill_names = [s.skill for s in analysis.skills[:5]]
    confidence = "High" if count >= 30 else "Medium" if count >= 8 else "Low"
    salary_text = (f"{pay.currency} {pay.middle_50_low:,.0f}-{pay.middle_50_high:,.0f} per {pay.period} (middle 50% of reported bounds)"
        if pay.middle_50_low is not None and pay.middle_50_high is not None and pay.period not in {"mixed", "unknown"}
        else "No comparable salary band could be calculated from disclosed pay")
    if count == 0:
        outlook = "Competitive"
        outlook_reason = "Unclassified: no postings were retrieved, so there is no evidence to assess hiring difficulty. Check credentials or broaden the search. This is not a finding that the market is competitive."
        summary = f"No postings were retrieved for {request.role} in {request.location}, so this run cannot assess market demand, pay, or skills. Check the API credentials or broaden the search and rerun."
    else:
        outlook = "Hard to fill" if count < 8 else "Competitive" if len(analysis.top_employers) >= 5 else "Favourable"
        outlook_reason = f"Based on {count} observed postings and {len(analysis.top_employers)} distinct employers; this is a proxy for competition, not a direct measure of candidate supply."
        summary = f"The search found {count} postings for {request.role} in {request.location}, with {analysis.recent_postings_30d} posted in the last 30 days. Pay disclosure was {pay.disclosed_share:.0%}; salary conclusions are directional."
    brief = MarketBrief(
        role=request.role, location=request.location,
        summary=summary,
        insights=[
            Insight(
                finding=f"{count} distinct postings matched; {analysis.recent_postings_30d} are dated within 30 days.",
                confidence=confidence,
                postings_behind=count,
            ),
            Insight(
                finding=f"Salary was disclosed in {pay.disclosed_count} of {count} postings ({pay.disclosed_share:.0%}).",
                confidence="Medium" if pay.disclosed_count >= 5 else "Low",
                postings_behind=pay.disclosed_count,
                caveat="API salary fields can omit pay mentioned only in description text.",
            ),
            Insight(
                finding=f"Frequently stated skills include: {', '.join(skill_names) if skill_names else 'insufficient structured text to identify a cluster'}.",
                confidence=confidence if skill_names else "Low",
                postings_behind=count,
            ),
        ],
        recommendations={"suggested_title": request.role, "salary_band": salary_text, "skills_to_highlight": skill_names},
        hiring_outlook=outlook,
        hiring_outlook_reason=outlook_reason,
        run_notes={"questions_asked": state.get("questions", []), "answers_given": state.get("clarifying_answers", {}),
            "postings_analyzed": count, "search_attempts": state.get("search_attempts", 0),
            "search_plan": state.get("search_plan", {}),
            "assumptions": ["Adzuna results are a sample, not a census of all open jobs.", "Adzuna numeric salary fields are treated as annual and reported in the country currency; values are not adjusted for cost of living."],
            "warnings": state.get("search_warnings", []) + state.get("analysis_warnings", [])}, analysis=analysis,
    )
    store.put(("talent_scout", "users", state.get("user_id", "default"), "preferences"),
              "profile", {"currency": request.currency})
    return {"brief": brief.model_dump(), "markdown": render_markdown(brief)}


def render_markdown(brief: MarketBrief) -> str:
    a = brief.analysis
    lines = [f"# Talent Market Brief: {brief.role} - {brief.location}", "", brief.summary, "", "## Insights"]
    for item in brief.insights:
        caveat = f" Caveat: {item.caveat}" if item.caveat else ""
        lines.append(f"- **{item.finding}** - {item.confidence} confidence, n={item.postings_behind}.{caveat}")
    lines += ["", "## Recommendations", f"- **Suggested title:** {brief.recommendations['suggested_title']}",
        f"- **Salary band:** {brief.recommendations['salary_band']}",
        f"- **Skills:** {', '.join(brief.recommendations['skills_to_highlight']) or 'Insufficient evidence'}",
        "", "## Hiring outlook", f"**{brief.hiring_outlook}.** {brief.hiring_outlook_reason}", "",
        "## Market data", f"- Relevant postings: {a.relevant_postings}", f"- Posted in last 30 days: {a.recent_postings_30d}",
        f"- Pay disclosed: {a.compensation.disclosed_count}/{a.relevant_postings} ({a.compensation.disclosed_share:.0%})",
        "", "## Run notes", f"- Search attempts: {brief.run_notes['search_attempts']}",
        f"- Questions: {json.dumps(brief.run_notes['questions_asked'], ensure_ascii=False)}",
        f"- Answers: {json.dumps(brief.run_notes['answers_given'], ensure_ascii=False)}",
        f"- Assumptions: {'; '.join(brief.run_notes['assumptions'])}"]
    if brief.run_notes.get("warnings"):
        lines += ["", "### Warnings", *[f"- {warning}" for warning in brief.run_notes["warnings"]]]
    lines += ["", "### Top employers", *[f"- {e['employer']}: {e['count']} postings" for e in a.top_employers]]
    lines += ["", "### Skills", *[f"- {s.skill}: {s.posting_count}/{a.relevant_postings} postings ({s.share:.0%})" for s in a.skills]]
    return "\n".join(lines)


def _route_clarification(state: ScoutState) -> str:
    return "clarify" if state.get("questions") else "plan"


def build_graph():
    graph = StateGraph(ScoutState)
    for name, fn in [("intake", intake), ("clarify", clarify), ("plan", plan_search),
                     ("approve_plan", approve_plan), ("fetch", fetch_with_tool),
                     ("deduplicate", deduplicate), ("broaden", broaden_search),
                     ("analyze_batch", analyze_batch), ("analyze", analyze_market), ("brief", write_brief)]:
        graph.add_node(name, fn)
    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", _route_clarification, {"clarify": "clarify", "plan": "plan"})
    graph.add_edge("clarify", "plan")
    graph.add_edge("plan", "approve_plan")
    graph.add_edge("approve_plan", "fetch")
    graph.add_edge("fetch", "deduplicate")
    graph.add_conditional_edges("deduplicate", route_analysis)
    graph.add_edge("broaden", "fetch")
    graph.add_edge("analyze_batch", "analyze")
    graph.add_edge("analyze", "brief")
    graph.add_edge("brief", END)
    return graph.compile(checkpointer=MemorySaver(), store=InMemoryStore())


scout_graph = build_graph()


def run_scout(request: HiringRequest, thread_id: str = "default", resume: dict[str, str] | None = None):
    config = {"configurable": {"thread_id": thread_id}}
    if resume is not None:
        from langgraph.types import Command
        return scout_graph.invoke(Command(resume=resume), config=config)
    return scout_graph.invoke({"request": request.model_dump()}, config=config)
