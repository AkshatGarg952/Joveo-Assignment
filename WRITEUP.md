# Talent Market Scout - design notes

## Architecture

The application is a Python LangGraph `StateGraph`. `ScoutState` holds the normalized hiring request, clarification questions and answers, search plan and approval, deduplicated postings, retry count, warnings, parallel batch results, analysis, and final brief. Nodes separate intake, clarification, planning, plan approval, API search, deduplication, analysis, and rendering. Conditional edges control both the clarification decision and the bounded retry decision. Above 200 postings, `Send` fans skill extraction into batches of 25 and the graph merges them before calculating the brief. A LangGraph `InMemoryStore` remembers currency by profile ID across graph runs until the process exits.

## Human-in-the-loop

Intake flags underspecified occupation labels and broad geographies. The clarification node calls LangGraph `interrupt()` with one or two concrete questions. After planning, a second interrupt asks the user to approve or edit title variants, location, date range, and target count. The CLI and Streamlit UI resume the same graph thread with `Command(resume=...)`; a `MemorySaver` checkpointer keeps the suspended state available.

## Failure modes

The live search needs Adzuna credentials and an OpenAI-compatible model API key. Adzuna coverage is not a census and numeric salary fields can be sparse; annualization and country currency are assumptions. Skill counts depend on model extraction and descriptions may be truncated at 5,000 characters. Model/API failures are captured in run notes where possible; a missing model credential prevents planning or analysis. The current competition label is a heuristic based on observed posting/employer counts, not a direct measurement of candidate supply.

## What I would build next

With more time, I would add durable storage for cross-process resume and persistent preferences, country-specific salary-period validation, source-level citations in the brief, and targeted reliability tests for timeouts, empty result sets, and malformed model responses.
