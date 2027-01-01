---
name: analyst-worker
description: Add or debug a worker, supervisor decision, structured prompt or streaming artifact in the dashboard's LangGraph AI analyst service under agent/.
---

# Change an analyst worker

Trace a representative chat turn through `agent/agent/graph.py` and the relevant classes in `agent/agent/workers/`. Identify the expected guardrail decision, sequence of workers, returned status and final artifact before editing.

1. For a new worker align `WORKER_LITERAL` and `SupervisorDecision` in `agent/agent/schemas.py` with `WORKER_NAMES`, construction in `MacroAgentGraph.__init__` and node registration in `_build_graph`. The graph derives supervisor edges from that list. Keep `FINISH` as the terminal decision.
2. Use a Pydantic response model with `with_structured_output` and keep the stable prompt prefix in `agent/agent/prompts.py`. Reuse the existing model tier and graph callbacks. Keep image data out of text-only worker history via `_message_text` and `_format_chat_history` in `agent/agent/history.py`.
3. Put external calls in `agent/agent/tools.py`. Use the existing shared async client and preserve the SQL reader role and sandbox boundaries. Return state updates compatible with `AgentState` reducers. Set `last_worker` and an explicit `last_worker_status` for empty, failed, blocked and successful paths. Reserve `NEEDS_DOWNLOAD` for a recoverable missing-data case.
4. Follow `isolated_worker_task` through `_sanitize_draft` and streaming when the supervisor finishes. Check `agent/main.py`, `app/core/api_client.py` and `app/pages/11_ai_agent_chat.py` together if the event or artifact shape changes.

Exercise routing with fake model responses and mocked tools. Check the actual state changes and terminal output. Include a failed or empty result and a follow-up turn. Existing examples include `agent/tests/test_downloader_routing.py`, `test_graph_llm_wiring.py` and `test_multimodal_messages.py`. Run the service checks for `agent` and any changed consumers.
