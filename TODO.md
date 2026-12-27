# TODO

> Flat backlog of the features still to implement and bugs still to fix.
> Completed work is reflected in `AGENTS.md` (delivered architecture) and the git
> history — this file tracks only what remains open.

## Short-term

* Verify the updated Triton image on an NVIDIA host. Check readiness and run Chronos, XGBoost and cuML clustering through the HTTP adapters. Confirm CUDA execution in the server logs.

## Medium-term

* **Agent eval harness** — Extend the SQL routing and news search worker tests to run prompts through the full LangGraph in `agent/agent/graph.py`. Assert the worker sequence, `last_worker_status` and key answer content for each prompt, including recovery after an on-demand download or a search failure.

## Long-term

* Interactive graph networks visualizing connections between countries in the global economy; dedicated graph-based analysis pages.

## Backlog

* New data source: Maddison Project Database.
* Dynamic, LLM-based macroeconomics reports rendered as documents.
