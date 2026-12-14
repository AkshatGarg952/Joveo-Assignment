from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from langgraph.types import Command

from .graph import missing_runtime_configuration, scout_graph
from .schemas import HiringRequest

app = typer.Typer(help="Build an evidence-backed talent market brief.")


@app.command()
def run(
    role: str = typer.Option(..., prompt=True),
    location: str = typer.Option(..., prompt=True),
    seniority: Optional[str] = typer.Option(None),
    work_arrangement: Optional[str] = typer.Option(None),
    currency: Optional[str] = typer.Option(None),
    profile_id: str = typer.Option("local-default", help="Preference profile key for remembered currency."),
    details: Optional[str] = typer.Option(None),
    output: Path = typer.Option(Path("output"), help="Directory for the JSON and Markdown brief."),
) -> None:
    """Run the scout; answer clarification questions when prompted."""
    load_dotenv()
    missing = missing_runtime_configuration()
    if missing:
        raise typer.BadParameter("Configure these values in .env before a live run: " + ", ".join(missing))
    request = HiringRequest(role=role, location=location, seniority=seniority,
                            work_arrangement=work_arrangement, currency=currency, extra_details=details)
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    result = scout_graph.invoke({"request": request.model_dump(), "user_id": profile_id}, config=config)
    while result.get("__interrupt__"):
        pause = result["__interrupt__"][0].value
        if pause.get("kind") == "clarification":
            typer.echo("A little more detail will make the search useful:")
            answers: dict[str, str] = {}
            for question in pause.get("questions", []):
                answer = typer.prompt(question)
                if "what kind of" in question.lower():
                    answers["role"] = answer
                elif "particular city" in question.lower():
                    answers["location"] = answer
                else:
                    answers["details"] = answer
            resume_value = answers
        elif pause.get("kind") == "search_plan_approval":
            plan = pause["plan"]
            typer.echo("Proposed search plan:")
            typer.echo(json.dumps(plan, indent=2))
            action = typer.prompt("Approve this plan, or type edit", default="approve").strip().lower()
            if action == "edit":
                titles = typer.prompt("Title variants, comma separated", default=", ".join(plan["titles"]))
                location_edit = typer.prompt("Search location", default=plan["location"])
                days = typer.prompt("Look-back days", default=str(plan["days_back"]))
                target = typer.prompt("Target postings", default=str(plan["target_postings"]))
                resume_value = {"action": "edit", "plan": {"titles": [x.strip() for x in titles.split(",") if x.strip()],
                    "location": location_edit, "days_back": int(days), "target_postings": int(target)}}
            else:
                resume_value = {"action": "approve"}
        else:
            raise RuntimeError(f"Unknown graph pause: {pause.get('kind')}")
        result = scout_graph.invoke(Command(resume=resume_value), config=config)
    brief = result["brief"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "brief.md").write_text(result["markdown"], encoding="utf-8")
    typer.echo(result["markdown"])
    typer.echo(f"\nSaved JSON and Markdown to {output.resolve()}")


if __name__ == "__main__":
    app()
