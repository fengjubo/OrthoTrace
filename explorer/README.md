# AgentTrace Explorer

A dependency-free browser UI over the actual final AgentTrace results. The local service reads the original Parquet and full-corpus tool records. Static data contain all 10,038 real trajectory summaries, 303 real patterns, and 27 bounded/redacted evidence snapshots; synthetic experiments are never included.

From the AgentTrace directory:

```bash
PYTHON=../final/.venv/bin/python ./scripts/run_explorer.sh
```

Open `http://127.0.0.1:8767`. The server binds only to loopback. Stop it with Ctrl-C. `PORT` overrides 8767. Python needs the existing project requirements, including pyarrow; the frontend needs no install or network CDN.

Views: behavior graph with scope filters; pattern definitions, full/simple adjusted ranking, subgroup estimates and real examples; opposite-outcome comparisons sharing task+model or task+harness; source evidence with original chat/tool-span retrieval and exact source locators. Scope filtering does not refit published estimates. The default pattern ranking is simple dual adjustment; full CAB remains selectable.

`/api/trace?session=...` returns local outputs and tool previews. `/api/span?session=...&step=...` returns the exact original canonical chat span. `/api/tool?session=...&span=...` returns the exact full-corpus tool span. Tool-step alignment uses span IDs, not temporal guessing. Raw fields can retain legacy model metadata; audited root identity is shown separately.

Source checks: `node --check explorer/dist/app.js`, `node explorer/check-ui.cjs` (minimal DOM stub, not an actual browser); actual HTTP integration: `../final/.venv/bin/python scripts/check_explorer_api.py` while the local service is running. Browser access host was unavailable, so visual/click/mobile end-to-end QA has not been claimed.

No online deployment is live. The new private Site registration is preserved in `.openai/hosting.json`, but automatic approval rejected exporting the research-derived package and snapshots to its remote source repository without explicit export authorization. No workaround or alternate remote upload was used. The static payload in `dist/` is fully reviewable locally; its evidence manifest states snapshot limits and redaction.
