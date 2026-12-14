from __future__ import annotations

import os
import time
from typing import Any

import requests
from langchain_core.tools import tool

COUNTRY_CURRENCY = {
    "au": "AUD", "at": "EUR", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "ie": "EUR", "in": "INR",
    "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD",
    "us": "USD", "za": "ZAR",
}


def _fetch_adzuna(
    titles: list[str], location: str, country_code: str, days_back: int = 30, limit: int = 30
) -> list[dict[str, Any]]:
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        raise RuntimeError("Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env to search live postings.")
    endpoint = f"https://api.adzuna.com/v1/api/jobs/{country_code.lower()}/search/1"
    found: dict[str, dict[str, Any]] = {}
    for title in titles[:4]:
        params = {"app_id": app_id, "app_key": app_key, "results_per_page": min(max(limit, 1), 50),
                  "what": title, "where": location, "max_days_old": days_back, "content-type": "application/json"}
        error: Exception | None = None
        for attempt in range(3):
            try:
                response = requests.get(endpoint, params=params, timeout=(5, 25))
                response.raise_for_status()
                payload = response.json()
                for item in payload.get("results", []):
                    job_id = str(item.get("id", ""))
                    if not job_id:
                        continue
                    salary_min, salary_max = item.get("salary_min"), item.get("salary_max")
                    found[job_id] = {"id": job_id, "title": item.get("title") or "",
                        "company": (item.get("company") or {}).get("display_name"),
                        "location": (item.get("location") or {}).get("display_name"),
                        "description": item.get("description") or "", "url": item.get("redirect_url"),
                        "created": item.get("created"), "salary_min": salary_min, "salary_max": salary_max,
                        "salary_period": "year" if salary_min is not None or salary_max is not None else None,
                        "currency": COUNTRY_CURRENCY.get(country_code.lower())}
                error = None
                break
            except (requests.RequestException, ValueError) as exc:
                error = exc
                if attempt < 2:
                    time.sleep(2**attempt)
        if error is not None:
            raise RuntimeError(f"Adzuna request failed after retries: {error}") from error
    return list(found.values())[:limit]


@tool
def search_jobs(titles: list[str], location: str, country_code: str, days_back: int = 30, limit: int = 30) -> list[dict[str, Any]]:
    """Search Adzuna for real job postings matching title variants and location."""
    return _fetch_adzuna(titles, location, country_code, days_back, limit)
