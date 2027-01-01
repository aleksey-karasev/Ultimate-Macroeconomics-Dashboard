"""LangGraph multi-agent orchestration for the AI analyst.

The guardrail screens each turn. The supervisor selects a worker from
:mod:`agent.workers` or finishes the turn. :class:`MacroAgentGraph` wires
these nodes into a ``StateGraph`` and streams results to the API.
"""

import asyncio
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from .history import WORKER_HISTORY_TURNS as WORKER_HISTORY_TURNS, _message_text
from .prompts import GUARDRAIL_SYSTEM_PROMPT, supervisor_system_prompt
from .schemas import AgentState, GuardrailDecision, SupervisorDecision
from .workers.chat import ChatAgent
from .workers.data import DownloaderAgent, SQLAgent
from .workers.sandbox import PlotlyAgent, TableAgent
from .workers.search import RAGAgent, WebSearchAgent

logger = logging.getLogger(__name__)

WORKER_NAMES = [
    "sql_agent",
    "plotly_agent",
    "table_agent",
    "rag_agent",
    "web_search",
    "downloader_agent",
    "chat_agent",
]

# Regex shortcuts for the heuristic guardrail. Anything matching the first
# pattern is auto-allowed (no LLM call); anything matching the second is
# auto-rejected. Everything else escalates to the LLM screening step.
_GUARDRAIL_ALLOW_SHORT_RE = re.compile(
    r"^\s*(hi|hello|hey|good\s*(morning|afternoon|evening)|"
    r"thanks|thank\s*you|ok|okay|cool|nice|got\s*it|"
    r"yes|no|sure|please|continue|more)[\s\.\!\?]*$",
    re.IGNORECASE,
)
_GUARDRAIL_BLOCK_RE = re.compile(
    r"\b(porn|nsfw|naked|nude|explicit|"
    r"kill\s+(yourself|myself)|suicide\s+(method|note|plan)|"
    r"how\s+to\s+(make|build|synthesi[sz]e)\s+(bomb|explosive|meth|cocaine|heroin|fentanyl)|"
    r"child\s+(porn|abuse|sexual)|cp\s+download|"
    r"malware|ransomware|keylogger|trojan|rootkit)\b",
    re.IGNORECASE,
)
# Topical keywords that mark a message as clearly in-scope for the dashboard.
# When present, the LLM screen is skipped — saves ~30s on routine questions.
_GUARDRAIL_IN_SCOPE_RE = re.compile(
    r"\b(gdp|inflation|unemployment|economy|economic|economi[ce]s?|finance|"
    r"financial|trade|export|import|currency|exchange\s*rate|interest\s*rate|"
    r"debt|deficit|budget|fiscal|monetary|bank|central\s*bank|fed|ecb|"
    r"stock|equit(y|ies)|market|index|indices|ticker|share|ohlc|nasdaq|s\s*&\s*p|"
    r"company|companies|earnings|dividend|portfolio|"
    r"world\s*bank|imf|wto|oecd|brics|eurozone|"
    r"demograph[a-z]+|population|fertility|mortality|life\s*expectancy|"
    r"education|literacy|enrol[lt]ment|"
    r"health|disease|hospital|"
    r"environment|emission|co2|climate|"
    r"politic[a-z]*|government|election|policy|sociolog[a-z]+|"
    r"econometric[a-z]*|regression|forecast|time\s*series|clustering|"
    r"chart|plot|graph|visuali[sz]e|table|data\s*science|"
    r"country|countries|nation|"
    r"explain|what\s+is|what\s+are|how\s+does|why|definition|formula|"
    r"compare|trend|over\s+time|since|between|"
    r"russia|usa|united\s*states|china|germany|france|uk|india|brazil|japan|"
    r"dashboard|agent|assistant|model|llm)\b",
    re.IGNORECASE,
)


class GuardrailAgent:
    """Screens the user's latest message with a heuristic-first, LLM-fallback flow.

    The fast path is a pair of regexes: short benign greetings and clearly
    in-scope keywords auto-pass without an LLM call (saves ~30s per turn on
    routine questions); obvious red-flag patterns auto-block. Only messages
    that don't match either side escalate to the structured-output LLM.
    """

    SYSTEM_PROMPT = GUARDRAIL_SYSTEM_PROMPT

    def __init__(self, llm: ChatOpenAI):
        """Bind the structured-output LLM used for the screening fallback."""
        self.llm = llm

    @staticmethod
    def _heuristic_verdict(message: str) -> str | None:
        """Return ``"allow"``, ``"block"``, or ``None`` (escalate to LLM)."""
        stripped = message.strip()
        if not stripped:
            return "allow"
        if _GUARDRAIL_BLOCK_RE.search(stripped):
            return "block"
        if _GUARDRAIL_ALLOW_SHORT_RE.match(stripped):
            return "allow"
        # A clearly in-scope keyword plus a reasonable length → auto-allow.
        # Short messages without in-scope keywords still escalate.
        if len(stripped) <= 600 and _GUARDRAIL_IN_SCOPE_RE.search(stripped):
            return "allow"
        return None

    async def ainvoke(self, state: AgentState) -> dict:
        """Screen the latest user message and emit a guardrail-decision delta."""
        last_user_msg = ""
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, HumanMessage):
                last_user_msg = _message_text(msg.content)
                break
        if not last_user_msg.strip():
            return {
                "guardrail_blocked": False,
                "guardrail_message": "",
                "trace": ["guardrail: empty message — passing through"],
            }

        verdict = self._heuristic_verdict(last_user_msg)
        if verdict == "allow":
            return {
                "guardrail_blocked": False,
                "guardrail_message": "",
                "trace": ["guardrail: heuristic allow (no LLM call)"],
            }
        if verdict == "block":
            logger.info("guardrail: heuristic block — pattern match")
            refusal = (
                "I can only help with macroeconomics, finance, politics, "
                "sociology, data science and related dashboard topics. "
                "Please rephrase your question."
            )
            return {
                "guardrail_blocked": True,
                "guardrail_message": refusal,
                "trace": ["guardrail: heuristic block"],
            }

        # Ambiguous — fall back to the LLM screen.
        try:
            structured_llm = self.llm.with_structured_output(GuardrailDecision)
            decision = GuardrailDecision.model_validate(
                await structured_llm.ainvoke(
                    [
                        SystemMessage(content=self.SYSTEM_PROMPT),
                        HumanMessage(content=last_user_msg),
                    ]
                )
            )
            if decision.is_inappropriate:
                logger.info("guardrail: LLM blocked — %s", decision.reason)
                refusal = (
                    decision.refusal_message.strip()
                    or "I can only help with macroeconomics, politics, "
                    "sociology, data science and related dashboard topics. "
                    "Please rephrase your question."
                )
                return {
                    "guardrail_blocked": True,
                    "guardrail_message": refusal,
                    "trace": ["guardrail: LLM blocked"],
                }
            return {
                "guardrail_blocked": False,
                "guardrail_message": "",
                "trace": ["guardrail: LLM allow"],
            }
        except Exception as exc:
            logger.warning("guardrail: error – %s — passing through", exc)
            return {
                "guardrail_blocked": False,
                "guardrail_message": "",
                "trace": [f"guardrail: error ({exc}) — passing through"],
            }


class MacroSupervisorAgent:
    """Executive supervisor: plans, picks the next worker, decides FINISH."""

    def __init__(self, llm: ChatOpenAI, max_retries: int = 3):
        """Bind the structured-output LLM and per-worker retry budget."""
        self.llm = llm
        self.max_retries = max_retries

    @staticmethod
    def _summarize_artifacts(artifacts: dict[str, Any]) -> str:
        """Build a compact metadata-only summary; never include raw data rows."""
        if not artifacts:
            return "No artifacts stored yet."
        lines: list[str] = []
        for key, value in artifacts.items():
            if key in ("latest_data", "latest_table"):
                rows = value.get("rows", value.get("records", []))
                cols = value.get("columns", [])
                lines.append(f"- {key}: {len(rows)} rows, columns={cols}")
            elif key == "latest_plotly":
                lines.append(f"- latest_plotly: chart titled '{value.get('title', 'untitled')}'")
            elif key == "latest_rag_results":
                count = len(value) if isinstance(value, list) else "?"
                lines.append(f"- latest_rag_results: {count} articles")
            elif key == "latest_web_results":
                count = len(value) if isinstance(value, list) else "?"
                lines.append(f"- latest_web_results: {count} results")
            else:
                lines.append(f"- {key}: (stored)")
        return "\n".join(lines)

    @staticmethod
    def _trim_results_history(results: list[str], keep_verbatim: int = 2) -> str:
        """Keep the most recent ``keep_verbatim`` results verbatim, summarise the rest.

        Without this trim, ``worker_results`` (annotated with ``operator.add``)
        grows unboundedly: each subsequent supervisor decision re-reads every
        prior worker's full output, which is both slow and noisy.
        """
        if not results:
            return "No workers have been called yet."
        if len(results) <= keep_verbatim:
            return "\n---\n".join(results)
        older = results[:-keep_verbatim]
        recent = results[-keep_verbatim:]
        older_block = "\n".join(f"- (earlier) {r.splitlines()[0][:200]}" for r in older)
        return (
            f"EARLIER RESULTS (summarised — full text dropped to keep prompt small):\n"
            f"{older_block}\n\n"
            f"RECENT RESULTS (verbatim):\n" + "\n---\n".join(recent)
        )

    def _build_system_prompt(self, state: AgentState) -> str:
        """Compose the supervisor system prompt from the current state."""
        current_plan = state.get("current_plan") or "No plan created yet."
        last_worker = state.get("last_worker") or "None"
        retry_count = state.get("retry_count", 0)
        last_status = state.get("last_worker_status") or "UNKNOWN"

        results_history = self._trim_results_history(list(state.get("worker_results", [])))
        artifacts_summary = self._summarize_artifacts(state.get("artifacts", {}))

        retry_status = (
            f"Last worker: '{last_worker}', consecutive retries: {retry_count}/{self.max_retries}"
        )
        if retry_count >= self.max_retries:
            retry_instruction = (
                f"CRITICAL: Maximum retries ({self.max_retries}) reached for "
                f"'{last_worker}'. You MUST NOT call this worker again right now. "
                "Change your plan or use a different worker."
            )
        else:
            retry_instruction = (
                "If the last worker's result was poor or incorrect, "
                "you may retry with modified instructions."
            )

        return supervisor_system_prompt(
            current_plan=current_plan,
            results_history=results_history,
            artifacts_summary=artifacts_summary,
            retry_status=retry_status,
            retry_instruction=retry_instruction,
            last_worker_status=last_status,
        )

    async def ainvoke(self, state: AgentState) -> dict:
        """Pick the next worker (or FINISH) given the current state."""
        try:
            logger.info("Router: deciding next worker...")
            system_prompt = self._build_system_prompt(state)
            messages: list = [SystemMessage(content=system_prompt)]
            for msg in state.get("messages", []):
                messages.append(msg)

            structured_llm = self.llm.with_structured_output(SupervisorDecision)
            decision = SupervisorDecision.model_validate(await structured_llm.ainvoke(messages))

            last_worker = state.get("last_worker")
            current_retries = state.get("retry_count", 0)

            if decision.next_worker == last_worker and decision.next_worker != "FINISH":
                new_retry = current_retries + 1
            else:
                new_retry = 0

            if new_retry > self.max_retries:
                logger.info(
                    "Router: max retries reached for '%s', falling back to chat_agent",
                    last_worker,
                )
                return {
                    "current_plan": (
                        decision.updated_plan + f"\n[System: max retries hit for {last_worker}]"
                    ),
                    "next_worker": "chat_agent",
                    "isolated_worker_task": (
                        f"The system repeatedly failed using the {last_worker} agent. "
                        "Inform the user and suggest what they could try differently."
                    ),
                    "last_worker": "chat_agent",
                    "retry_count": 0,
                    "trace": [f"Router: max retries for {last_worker}, falling back to chat_agent"],
                }

            logger.info("Router: selected '%s'", decision.next_worker)
            return {
                "current_plan": decision.updated_plan,
                "next_worker": decision.next_worker,
                "isolated_worker_task": decision.isolated_worker_task,
                "last_worker": decision.next_worker,
                "retry_count": new_retry,
                "trace": [f"Router: selected {decision.next_worker}"],
            }
        except Exception as exc:
            logger.exception("Router: critical error during decision")
            return {
                "next_worker": "FINISH",
                "isolated_worker_task": (
                    "I apologise, but I encountered an internal planning error. "
                    "Please try rephrasing your request."
                ),
                "trace": [f"Router: critical error – {exc}"],
            }


class MacroAgentGraph:
    """Builds and wraps the LangGraph multi-agent graph."""

    # How big each streamed chunk of the supervisor draft is, and the delay
    # between chunks. The dashboard chat UI just appends each delta, so we
    # cut the draft into small bursts to keep the streaming feel without
    # paying for another LLM call.
    DRAFT_STREAM_CHUNK_CHARS = 24
    DRAFT_STREAM_DELAY_SECONDS = 0.01

    def __init__(
        self,
        base_url: str,
        model_name: str,
        fast_model_name: str,
        api_key: str,
        max_retries: int = 3,
        recursion_limit: int = 30,
    ):
        """Build the strong/fast ``ChatOpenAI`` pair and assemble the StateGraph.

        The two models share the endpoint and credentials but differ in
        capability. ``smart_llm`` (``model_name``) does the reasoning-heavy
        work — planning, SQL/Plotly code generation and the final answer —
        while ``fast_llm`` (``fast_model_name``) handles the cheap in-scope
        screen and the lightweight workers to cut latency and cost. An empty
        ``fast_model_name`` falls back to the strong model, preserving the
        previous single-model behaviour. ``UsageTracker`` is attached at the
        graph level, so token accounting spans both models automatically.
        """

        def _build_llm(model: str) -> ChatOpenAI:
            return ChatOpenAI(
                base_url=base_url,
                model=model,
                api_key=api_key,
                temperature=0,
                max_retries=3,
                stream_usage=True,
            )

        self.smart_llm = _build_llm(model_name)
        self.fast_llm = _build_llm(fast_model_name or model_name)
        self.max_retries = max_retries
        self.recursion_limit = recursion_limit

        # Strong model: planning, code generation and the final answer.
        self.supervisor = MacroSupervisorAgent(llm=self.smart_llm, max_retries=max_retries)
        self.sql_agent = SQLAgent(llm=self.smart_llm)
        self.plotly_agent = PlotlyAgent(llm=self.smart_llm)
        self.chat_agent = ChatAgent(llm=self.smart_llm)

        # Fast model: in-scope screening + lightweight workers.
        self.guardrail = GuardrailAgent(llm=self.fast_llm)
        self.table_agent = TableAgent(llm=self.fast_llm)
        self.rag_agent = RAGAgent(llm=self.fast_llm)
        self.web_search_agent = WebSearchAgent(llm=self.fast_llm)
        self.downloader_agent = DownloaderAgent(llm=self.fast_llm)

        self.graph = self._build_graph()

    def _build_graph(self):
        """Wire every worker into a ``StateGraph`` with conditional edges."""
        # ty cannot see TypedDict's __required_keys__ and __optional_keys__ on AgentState.
        builder = StateGraph(AgentState)  # ty: ignore[invalid-argument-type]

        builder.add_node("guardrail", self.guardrail.ainvoke)
        builder.add_node("supervisor", self.supervisor.ainvoke)
        builder.add_node("sql_agent", self.sql_agent.ainvoke)
        builder.add_node("plotly_agent", self.plotly_agent.ainvoke)
        builder.add_node("table_agent", self.table_agent.ainvoke)
        builder.add_node("rag_agent", self.rag_agent.ainvoke)
        builder.add_node("web_search", self.web_search_agent.ainvoke)
        builder.add_node("downloader_agent", self.downloader_agent.ainvoke)
        builder.add_node("chat_agent", self.chat_agent.ainvoke)

        builder.set_entry_point("guardrail")

        builder.add_conditional_edges(
            "guardrail",
            lambda state: "blocked" if state.get("guardrail_blocked") else "ok",
            {"blocked": END, "ok": "supervisor"},
        )

        builder.add_conditional_edges(
            "supervisor",
            lambda state: state["next_worker"],
            {name: name for name in WORKER_NAMES} | {"FINISH": END},
        )

        for name in WORKER_NAMES:
            builder.add_edge(name, "supervisor")

        return builder.compile()

    @staticmethod
    def _build_initial_state(
        message: str,
        chat_history: list[dict],
        images: list[str] | None = None,
    ) -> dict:
        """Convert raw chat history + the current message into a LangGraph state.

        When ``images`` (base64 data URIs) are supplied, the current turn becomes
        a multimodal ``HumanMessage`` whose ``content`` is a list of OpenAI
        content-parts (one ``text`` part + one ``image_url`` part per image), the
        same shape used by ``/plots/interpret``. Only the vision-capable supervisor
        receives the raw messages, so the images are visible there; text workers see
        the text-only history via :func:`_message_text`.
        """
        messages: list = []
        for msg in chat_history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        if images:
            content_parts: list[dict[str, Any]] = [{"type": "text", "text": message}]
            content_parts.extend({"type": "image_url", "image_url": {"url": uri}} for uri in images)
            messages.append(HumanMessage(content=content_parts))
        else:
            messages.append(HumanMessage(content=message))

        return {
            "messages": messages,
            "worker_results": [],
            "current_plan": "",
            "next_worker": "",
            "isolated_worker_task": "",
            "artifacts": {},
            "last_worker": "",
            "last_worker_status": "UNKNOWN",
            "retry_count": 0,
            "trace": [],
            "guardrail_blocked": False,
            "guardrail_message": "",
        }

    _LEAK_PATTERN = re.compile(
        r"(SQL_AGENT|PLOTLY_AGENT|TABLE_AGENT|RAG_AGENT|WEB_SEARCH|"
        r"DOWNLOADER_AGENT|CHAT_AGENT|sql_agent|plotly_agent|table_agent|"
        r"rag_agent|web_search|downloader_agent|chat_agent|"
        r"NEEDS_DOWNLOAD|last_worker_status|isolated_worker_task|"
        r"sandbox|traceback|Traceback)",
    )

    @classmethod
    def _sanitize_draft(cls, draft: str) -> str:
        """Drop obvious internal-detail leaks from the supervisor's FINISH draft.

        The supervisor is told never to leak worker names / retry / SQL /
        sandbox details, but smaller models occasionally slip. This is a
        last-mile guard: any line containing a leak token is dropped. We do
        NOT rewrite the prose — we only strip leaking lines and trim.
        """
        if not draft:
            return draft
        kept_lines: list[str] = []
        for line in draft.splitlines():
            if cls._LEAK_PATTERN.search(line):
                continue
            kept_lines.append(line)
        cleaned = "\n".join(kept_lines).strip()
        return cleaned or draft.strip()

    async def _stream_supervisor_draft(self, draft: str):
        """Chunk-stream the supervisor's drafted FINISH answer to the user.

        Replaces the old ``_stream_final_synthesis`` LLM call. The supervisor
        already wrote the polished markdown answer in ``isolated_worker_task``
        when it picked FINISH, so we just emit it in small bursts to preserve
        the streaming-chat feel — no additional model call, no risk of the
        synthesis step altering numbers.
        """
        if not draft:
            return
        for i in range(0, len(draft), self.DRAFT_STREAM_CHUNK_CHARS):
            yield draft[i : i + self.DRAFT_STREAM_CHUNK_CHARS]
            if self.DRAFT_STREAM_DELAY_SECONDS > 0:
                await asyncio.sleep(self.DRAFT_STREAM_DELAY_SECONDS)

    async def astream_events(
        self,
        message: str,
        chat_history: list[dict] | None = None,
        usage_tracker: Any | None = None,
        langfuse_handler: Any | None = None,
        trace_metadata: dict[str, Any] | None = None,
        images: list[str] | None = None,
    ):
        """Yield events the API layer relays to the chat UI.

        Event types:
          - {"type": "step", "node": <node_name>}
          - {"type": "token", "delta": <str>}
          - {"type": "final", "response": <str>, "artifacts": {...}}
          - {"type": "error", "response": <str>}

        ``langfuse_handler`` (when supplied) is attached as an extra LangChain
        callback so the whole run — every worker, tool and LLM call — is traced
        in Langfuse alongside the ``usage_tracker``. ``trace_metadata`` may carry
        Langfuse trace attributes (``langfuse_session_id`` / ``langfuse_user_id``
        / ``langfuse_tags``) that surface on the trace.
        """
        state = self._build_initial_state(message, chat_history or [], images)
        accumulated_artifacts: dict[str, Any] = {}
        last_isolated_task = ""
        final_state: dict[str, Any] = {}

        graph_config: dict[str, Any] = {"recursion_limit": self.recursion_limit}
        callbacks = [cb for cb in (usage_tracker, langfuse_handler) if cb is not None]
        if callbacks:
            graph_config["callbacks"] = callbacks
        if langfuse_handler is not None:
            # Name the root run so the Langfuse trace is grouped/searchable, and
            # forward any session/user/tag attributes onto the trace.
            graph_config["run_name"] = "macro-agent-chat"
            metadata = {k: v for k, v in (trace_metadata or {}).items() if v is not None}
            if metadata:
                graph_config["metadata"] = metadata

        try:
            async for chunk in self.graph.astream(state, config=graph_config):
                for node_name, output in chunk.items():
                    if not isinstance(output, dict):
                        continue

                    yield {"type": "step", "node": node_name}

                    if output.get("artifacts"):
                        accumulated_artifacts.update(output["artifacts"])

                    if output.get("isolated_worker_task"):
                        last_isolated_task = output["isolated_worker_task"]

                    if output.get("guardrail_blocked"):
                        final_state = {
                            "guardrail_blocked": True,
                            "guardrail_message": output.get("guardrail_message", ""),
                        }
                    elif output.get("guardrail_message"):
                        final_state["guardrail_message"] = output["guardrail_message"]

                    if output.get("worker_results"):
                        final_state.setdefault("worker_results", [])
                        final_state["worker_results"].extend(output["worker_results"])

                    if output.get("messages"):
                        final_state.setdefault("messages", [])
                        final_state["messages"].extend(output["messages"])

            yield {"type": "step", "node": "FINISH"}

            if final_state.get("guardrail_blocked"):
                refusal = (
                    final_state.get("guardrail_message")
                    or "I can only help with macroeconomics, politics, "
                    "sociology, data science and related dashboard topics."
                )
                for ch in refusal:
                    yield {"type": "token", "delta": ch}
                yield {
                    "type": "final",
                    "response": refusal,
                    "artifacts": {},
                }
                return

            draft = self._sanitize_draft(last_isolated_task) or ("I could not produce a response.")

            collected: list[str] = []
            try:
                async for delta in self._stream_supervisor_draft(draft):
                    collected.append(delta)
                    yield {"type": "token", "delta": delta}
            except Exception:
                logger.exception("Supervisor draft streaming failed")
                if not collected:
                    for ch in draft:
                        yield {"type": "token", "delta": ch}
                yield {
                    "type": "final",
                    "response": "".join(collected) or draft,
                    "artifacts": accumulated_artifacts,
                }
                return

            yield {
                "type": "final",
                "response": "".join(collected) or draft,
                "artifacts": accumulated_artifacts,
            }
        except Exception as exc:
            logger.exception("Graph astream failed")
            yield {
                "type": "error",
                "response": f"An error occurred: {exc}",
            }
