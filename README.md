# Talent Market Scout Agent

A human-in-the-loop market research agent built with LangGraph and LangChain. It accepts a role and location, clarifies ambiguous requests, asks an LLM to plan and operate a real Adzuna search tool, deduplicates results, broadens a thin search up to two times, and writes a Pydantic-validated JSON and Markdown brief.

## What it does

- Typed graph state with explicit intake, clarify, plan, fetch, deduplicate, analyze, and brief nodes.
- `interrupt()` and `Command(resume=...)` clarification flow backed by a `MemorySaver` checkpointer.
- Second interrupt for search-plan approval or edits before the API is called.
- Model-bound `@tool` for live Adzuna job search, request timeouts, retry for transient errors, and stable-ID deduplication.
- Structured Pydantic search plan, skill extraction, analysis, and final brief, with correction retries and a deterministic search-plan fallback.
- Skill extraction in batches of 25 postings (up to 1,000 postings); results fan out with LangGraph `Send` when a search returns more than 200 postings.
- LangGraph Store remembers currency by profile ID across graph runs in the same app process.
- Salary disclosure share and numeric ranges based on API salary fields; no unsupported currency conversion.
- CLI and optional Streamlit interface.

## Setup

Requires Python 3.11 or newer, an Adzuna API key, and either an OpenAI API key or a Gemini API key. Select the model provider with `LLM_PROVIDER`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ui]"
Copy-Item .env.example .env
```

Set `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`, then choose one model provider in `.env` (the example defaults to Gemini):

- OpenAI: `LLM_PROVIDER=openai` and set `OPENAI_API_KEY` (optionally `OPENAI_MODEL` and `OPENAI_BASE_URL`).
- Gemini: `LLM_PROVIDER=gemini` and set `GEMINI_API_KEY` (optionally `GEMINI_MODEL`). A Google AI Studio key works; no OpenAI key is needed.

The Gemini integration supports LangChain tool binding and Pydantic structured output. The UI and CLI stop with a configuration message when required credentials are missing, instead of presenting an empty search as market evidence. Optionally set `DEFAULT_CURRENCY`, `MIN_POSTINGS`, and `MAX_SEARCH_RETRIES`. The retry cap is clamped to two.

## Run

```powershell
talent-scout run --role "Data Analyst" --location "Bengaluru, India" --currency INR
```

For a vague request, answer the clarification prompt. Review or edit the proposed search plan before the API is called. The CLI resumes both pauses on the same graph thread. Outputs are written to `output/brief.json` and `output/brief.md` by default.

Optional web UI:

```powershell
streamlit run src/talent_scout/ui.py
```

## Deploy to Streamlit Community Cloud

The repo includes `requirements.txt` for Community Cloud and reads secrets from `st.secrets` before initializing the graph. Before deploying, make sure your public GitHub repository contains the app source, `pyproject.toml`, `requirements.txt`, `.env.example`, README, write-up, and sample runs. Do not commit `.env`, real keys, or the assessment PDF. The app has no login or request quota, so anyone who can reach its public URL may consume your provider/API quota.

1. Push the project to a GitHub repository. Community Cloud needs access to that repository; its docs say you need admin permission to deploy it.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and choose **Create app**.
3. Select your repository and `main` branch. Set the app file path to `src/talent_scout/ui.py`.
4. In **Advanced settings**, choose Python 3.12 and add these values in the **Secrets** box:

   ```toml
   LLM_PROVIDER = "gemini"
   GEMINI_API_KEY = "your-gemini-api-key"
   GEMINI_MODEL = "gemini-3.6-flash"
   ADZUNA_APP_ID = "your-adzuna-app-id"
   ADZUNA_APP_KEY = "your-adzuna-app-key"
   DEFAULT_CURRENCY = "INR"
   LLM_TIMEOUT = "45"
   ```

   Keep the keys in the cloud Secrets setting only; never add them to the GitHub repository.
5. Deploy, wait for the app health check, then test one clear request and one ambiguous request. Check **Manage app > Logs** if the build or first run fails.

Community Cloud reads Python dependencies from `requirements.txt`; its deployment flow lets you select the Python version and paste secrets in Advanced settings. See [deployment steps](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [dependency setup](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), and [secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

## Graph and routing

```mermaid
flowchart LR
  A[Intake] -->|ambiguous| B[Clarify interrupt]
  A -->|clear| C[Plan search]
  B --> C --> I[Plan approval interrupt]
  C --> I --> D[Model calls Adzuna tool]
  D --> E[Deduplicate]
  E -->|over 200 postings| J[Parallel Send batches]
  J --> F[Merge analysis]
  E -->|enough or retries exhausted| F
  E -->|thin, at most 2 retries| G[Broaden]
  G --> D
  F --> H[Structured brief]
```

The graph uses a typed `ScoutState` with the request, questions and answers, search plan, posting collection, attempts and warnings, analysis, and final outputs. Intake asks only for missing role discipline or broad geography. The threshold for “enough” defaults to eight unique postings. Insight confidence is High at 30+ postings, Medium at 8-29, and Low below eight; salary disclosure confidence is Medium at five or more disclosures and Low below five. Confidence describes evidence volume, not statistical certainty.

## Data and limitations

The API tool sends up to four related title variants per request and caps each search at 50 results. The graph will keep searching until it reaches `MIN_POSTINGS` or exhausts the initial search plus two broadened attempts. API errors are included in run notes and the graph still produces a brief from any data it has. When no data is available, the brief says so rather than inventing values.

Adzuna coverage is a sample, not all open jobs. Salary fields may be missing and are treated as annual in the API's country currency; the country currency mapping is explicit in `jobs_api.py`. The calculation uses each posting's midpoint when both salary bounds exist, then reports the median and middle 50% of those posting-level estimates. Pay shown only in description text is not parsed. Skill extraction depends on the configured model. Hiring outlook is a simple proxy from posting volume and employer variety, not a measured candidate-to-job ratio. The in-memory checkpointer supports pauses within the running process; use a durable checkpointer for multi-worker deployments. The `InMemoryStore` remembers currency by `user_id` across graph threads but resets when the process exits; use a persistent LangGraph Store backend to retain preferences across restarts. Structured-output calls retry twice after the first attempt. Search planning falls back to the requested role and a country guess if the model keeps returning invalid data; batch extraction failures are recorded as warnings.

## Samples and write-up

See [`samples/README.md`](samples/README.md) for two reproducible runs. Live result files require Adzuna and model credentials; none were configured in this workspace. The design write-up is [`WRITEUP.md`](WRITEUP.md).

## Security

Keep `.env` local. Never commit API keys, client data, or the assessment PDF.
