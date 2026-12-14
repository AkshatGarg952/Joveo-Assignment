# Sample runs

Live sample outputs are intentionally not fabricated. The workspace did not have Adzuna or model credentials, so these deliverables remain to be generated. Run the agent with your credentials; the resulting `brief.json` and `brief.md` are written to the requested directories.

Suggested runs from the repository root:

```powershell
talent-scout run --role "Data Analyst" --location "Bengaluru, India" --currency INR --output samples/clear-request
talent-scout run --role "Engineer" --location "Texas" --currency USD --output samples/ambiguous-request
```

The first run skips clarification. The second asks for the engineering discipline and search geography, then pauses again for search-plan approval. Keep both output directories in `samples/` when committing the runs. Do not use the empty-result output produced when API credentials are missing as a market sample.
