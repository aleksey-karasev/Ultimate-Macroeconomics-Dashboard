"""SQL exploration, missing-data detection and on-demand ingestion."""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..history import _format_chat_history
from ..prompts import sql_agent_step_prompt
from ..schemas import AgentState, DownloadPlan, SQLGeneration
from ..tools import get_database_schema_text, ingest_data, run_sql_query
from . import logger


def _lookup_tables(query: str) -> set[str]:
    """Recognize the plain and public-qualified FROM/JOIN targets in worker queries."""
    # A model may refer to another query inside a string or a SQL comment.
    sql = re.sub(r"'(?:''|[^'])*'|--[^\n]*|/\*.*?\*/", " ", query, flags=re.DOTALL)
    return set(re.findall(r'\b(?:from|join)\s+(?:"?public"?\.)?"?(\w+)', sql.lower()))


def _detect_missing_source(previous_steps: list[dict]) -> str | None:
    """Identify a missing market asset or regional indicator from the last lookup.

    Tickers and pairs can be queried directly. Regional downloads require an
    empty indicator lookup, since missing observations for a year or region
    say nothing about whether the indicator has already been ingested.
    """
    if not previous_steps:
        return None
    last = previous_steps[-1]
    if last["result"].get("error") or last["result"].get("row_count") != 0:
        return None
    tables = _lookup_tables(last["query"])
    for source, metadata, observations in (
        ("yahoo", "yahoo_metadata", "yahoo_historical_prices"),
        ("binance", "binance_metadata", "binance_historical_prices"),
        ("fred", "fred_state_indicators", "fred_state_indicator_values"),
        ("eurostat", "eurostat_indicators", "eurostat_indicator_values"),
    ):
        if source in {"fred", "eurostat"} and observations in tables:
            continue
        if metadata not in tables and observations not in tables:
            continue
        if any(
            step["result"].get("row_count", 0) > 0 and metadata in _lookup_tables(step["query"])
            for step in previous_steps[:-1]
        ):
            continue
        return source
    return None


class SQLAgent:
    """Worker that issues up to ``MAX_SQL_STEPS`` read-only SELECTs against Postgres."""

    MAX_SQL_STEPS = 5

    def __init__(self, llm: ChatOpenAI):
        """Bind the structured-output LLM for SQL generation."""
        self.llm = llm

    @staticmethod
    def _build_history_block(previous_steps: list[dict]) -> str:
        if not previous_steps:
            return ""
        parts: list[str] = []
        for i, step in enumerate(previous_steps, 1):
            header = f"--- Step {i} ---\nThought: {step['thought']}\nQuery: {step['query']}\n"
            if error := step["result"].get("error"):
                parts.append(f"{header}Query failed: {str(error)[:500]}")
                continue
            rows = step["result"].get("rows", [])
            sample = rows[:5]
            parts.append(
                f"{header}Rows returned: {step['result'].get('row_count', 0)}\n"
                f"Columns: {step['result'].get('columns', [])}\n"
                f"Sample rows (first 5): {json.dumps(sample, default=str)[:1500]}"
            )
        return "\nPREVIOUS EXPLORATION STEPS:\n" + "\n\n".join(parts) + "\n"

    async def ainvoke(self, state: AgentState) -> dict:
        task = state["isolated_worker_task"]
        chat_history_block = _format_chat_history(list(state.get("messages", [])))
        logger.info("sql_agent: starting multi-step exploration")
        try:
            schema_text = get_database_schema_text()
            structured_llm = self.llm.with_structured_output(SQLGeneration)

            previous_steps: list[dict] = []
            for step_num in range(1, self.MAX_SQL_STEPS + 1):
                prompt = sql_agent_step_prompt(
                    schema_text=schema_text,
                    chat_history_block=chat_history_block,
                    task=task,
                    history_block=self._build_history_block(previous_steps),
                )
                gen = SQLGeneration.model_validate(
                    await structured_llm.ainvoke([SystemMessage(content=prompt)])
                )

                result = await run_sql_query(gen.sql_query)

                previous_steps.append(
                    {
                        "thought": gen.thought_process,
                        "query": gen.sql_query,
                        "result": result,
                    }
                )

                if gen.is_final_step and not result.get("error"):
                    logger.info(
                        "sql_agent: final step reached at step %d — %d rows",
                        step_num,
                        result.get("row_count", 0),
                    )
                    break

            # Do not promote earlier catalogue rows to data when the last
            # query failed or returned nothing after exhausting the step budget.
            final_result = previous_steps[-1]["result"]
            if error := final_result.get("error"):
                return {
                    "worker_results": [f"SQL_AGENT ERROR: {error}"],
                    "last_worker_status": "ERROR",
                    "trace": [f"sql_agent: query failed after {len(previous_steps)} steps"],
                }

            if not final_result.get("rows"):
                step_lines = []
                indicator_match_step: dict | None = None
                for i, s in enumerate(previous_steps):
                    err = s["result"].get("error")
                    info = err if err else f"{s['result'].get('row_count', 0)} rows"
                    step_lines.append(f"  Step {i + 1}: {s['query'][:120]} -> {info}")
                    if (
                        "world_bank_database_indicators" in _lookup_tables(s["query"])
                        and s["result"].get("row_count", 0) > 0
                    ):
                        indicator_match_step = s
                steps_summary = "\n".join(step_lines)

                if indicator_match_step is not None and "world_bank_indicators" in _lookup_tables(
                    previous_steps[-1]["query"]
                ):
                    candidate_rows = indicator_match_step["result"].get("rows", [])[:5]
                    db_id_match = re.search(
                        r"database_id\s*=\s*(\d+)",
                        indicator_match_step["query"],
                        re.IGNORECASE,
                    )
                    db_id_value = db_id_match.group(1) if db_id_match else "2"
                    first_indicator_id = (
                        candidate_rows[0].get("id") if candidate_rows else "(unknown)"
                    )
                    candidate_lines = [
                        f"    indicator_id={row.get('id', '?')} | "
                        f"description={(row.get('description') or '')[:140]}"
                        for row in candidate_rows
                    ]
                    candidates_block = "\n".join(candidate_lines) or "    (no candidates extracted)"
                    return {
                        "worker_results": [
                            f"SQL_AGENT NEEDS_DOWNLOAD: indicator found in "
                            f"database_indicators (db_id={db_id_value}) but the "
                            f"`indicators` table has no rows for it yet — it has "
                            f"not been downloaded.\n"
                            f"Best match: indicator_id={first_indicator_id}, "
                            f"db_id={db_id_value}.\n"
                            f"All candidates from database_indicators:\n"
                            f"{candidates_block}\n"
                            f"Route to downloader_agent and pass the EXACT "
                            f"indicator_id and db_id of the candidate that best "
                            f"matches the user's request, then retry sql_agent.\n"
                            f"Steps taken:\n{steps_summary}"
                        ],
                        "last_worker_status": "NEEDS_DOWNLOAD",
                        "trace": [
                            f"sql_agent: NEEDS_DOWNLOAD "
                            f"(candidate={first_indicator_id}, db={db_id_value}, "
                            f"{len(previous_steps)} steps)"
                        ],
                    }

                source = _detect_missing_source(previous_steps)
                if source is not None:
                    identifier = {
                        "yahoo": "Yahoo ticker",
                        "binance": "full USDT-quoted Binance spot pair symbol",
                        "fred": "representative single-state FRED series_id",
                        "eurostat": "Eurostat dataset code and dimension filters",
                    }[source]
                    return {
                        "worker_results": [
                            f"SQL_AGENT NEEDS_DOWNLOAD (source={source}): no matching data.\n"
                            f"Route to downloader_agent with source={source} and the "
                            f"{identifier} for the request, then retry sql_agent.\n"
                            f"Steps taken:\n{steps_summary}"
                        ],
                        "last_worker_status": "NEEDS_DOWNLOAD",
                        "trace": [
                            f"sql_agent: NEEDS_DOWNLOAD (source={source}, "
                            f"{len(previous_steps)} steps)"
                        ],
                    }

                return {
                    "worker_results": [
                        f"SQL_AGENT EMPTY: Could not retrieve data after "
                        f"{len(previous_steps)} steps.\nSteps taken:\n{steps_summary}"
                    ],
                    "last_worker_status": "EMPTY",
                    "trace": [f"sql_agent: empty after {len(previous_steps)} steps"],
                }

            truncated_note = " [TRUNCATED]" if final_result.get("truncated") else ""
            steps_trace = " → ".join(
                f"step{i + 1}({s['result'].get('row_count', '?')}rows)"
                for i, s in enumerate(previous_steps)
            )
            logger.info(
                "sql_agent: completed — %d rows after %d steps",
                final_result["row_count"],
                len(previous_steps),
            )
            return {
                "worker_results": [
                    f"SQL_AGENT SUCCESS: {final_result['row_count']} rows returned "
                    f"after {len(previous_steps)} steps. "
                    f"Columns: {final_result['columns']}.{truncated_note}"
                ],
                "artifacts": {"latest_data": final_result},
                "last_worker_status": "SUCCESS",
                "trace": [
                    f"sql_agent: {steps_trace} → "
                    f"final {final_result['row_count']} rows, "
                    f"cols={final_result['columns']}"
                ],
            }
        except Exception as exc:
            logger.exception("sql_agent: error")
            return {
                "worker_results": [f"SQL_AGENT ERROR: {exc}"],
                "last_worker_status": "ERROR",
                "trace": [f"sql_agent: exception – {exc}"],
            }


class DownloaderAgent:
    """Worker that on-demand-ingests one unit of data from WB / Yahoo / Binance / FRED / Eurostat."""

    EXTRACT_SYSTEM_PROMPT = (
        "You decide which single unit of data to download on demand and from "
        "which `source`, then output structured fields.\n"
        "- source='worldbank': the supervisor's task ALREADY contains the exact "
        "`indicator_id` (e.g. 'NY.GDP.MKTP.CD') and `db_id` (e.g. 2), discovered "
        "by sql_agent from the `database_indicators` master table — read them out "
        "VERBATIM, never invent them. Set indicator_id and db_id.\n"
        "- source='yahoo': there is NO catalogue to look up, so infer the correct "
        "Yahoo Finance `ticker` from the asset the user named using your own "
        "knowledge (e.g. Apple → AAPL, S&P 500 → ^GSPC, Palantir → PLTR). Set "
        "ticker.\n"
        "- source='binance': there is NO catalogue, so infer the FULL Binance "
        "spot pair `symbol`, quoted in USDT, from the coin the user named "
        "(e.g. Bitcoin → BTCUSDT, Solana → SOLUSDT, Litecoin → LTCUSDT). Set "
        "symbol.\n"
        "- source='fred': US-state indicators. There is NO catalogue, so infer a "
        "representative single-state FRED `series_id` for the concept the user "
        "named (e.g. state unemployment → CAUR, per-capita personal income → "
        "CAPCPI, personal consumption → CAPCE); the whole 50-state + DC panel is "
        "fetched from that one series. Set series_id.\n"
        "- source='eurostat': EU sub-national (NUTS-2 region) indicators. There is "
        "NO catalogue, so infer the Eurostat `dataset` code for the concept the "
        "user named (e.g. regional GDP → nama_10r_2gdp, regional unemployment → "
        "lfst_r_lfu3rt, regional population → demo_r_pjanaggr3) and, when needed, "
        "`filters` pinning its extra dimensions to one category "
        "(e.g. {'unit': 'EUR_HAB'} for GDP per capita, "
        "{'sex': 'T', 'age': 'Y_GE15', 'unit': 'PC'} for an unemployment rate); the "
        "whole NUTS-2 region panel is fetched from that dataset. Set dataset (and "
        "filters if applicable).\n"
        "The supervisor's task states which source to use; output only the "
        "fields for that source."
    )

    def __init__(self, llm: ChatOpenAI):
        """Bind the structured-output LLM that extracts the download plan."""
        self.llm = llm

    @staticmethod
    def _build_payload(plan: DownloadPlan) -> tuple[str, dict]:
        """Map a ``DownloadPlan`` to ``(identifier, /ingest body)`` by source.

        Args:
            plan: The structured download plan from the LLM.

        Returns:
            ``(identifier, payload)`` where ``identifier`` is the human-readable
            id used in status messages and ``payload`` is the ``/ingest`` body.

        Raises:
            ValueError: When required fields for the source are missing.
        """
        if plan.source == "worldbank":
            if not plan.indicator_id or plan.db_id is None:
                raise ValueError("worldbank download needs indicator_id and db_id")
            return plan.indicator_id, {
                "source": "worldbank",
                "indicator_id": plan.indicator_id,
                "db_id": plan.db_id,
            }
        if plan.source == "yahoo":
            if not plan.ticker:
                raise ValueError("yahoo download needs a ticker")
            return plan.ticker, {"source": "yahoo", "ticker": plan.ticker}
        if plan.source == "binance":
            if not plan.symbol:
                raise ValueError("binance download needs a symbol")
            return plan.symbol, {"source": "binance", "symbol": plan.symbol}
        if plan.source == "fred":
            if not plan.series_id:
                raise ValueError("fred download needs a series_id")
            return plan.series_id, {"source": "fred", "series_id": plan.series_id}
        if plan.source == "eurostat":
            if not plan.dataset:
                raise ValueError("eurostat download needs a dataset")
            return plan.dataset, {
                "source": "eurostat",
                "dataset": plan.dataset,
                "filters": plan.filters or {},
            }
        raise ValueError(f"Unknown download source: {plan.source}")

    async def ainvoke(self, state: AgentState) -> dict:
        """Extract the download plan and call ``downloader_extra/ingest``."""
        task = state["isolated_worker_task"]
        logger.info("downloader_agent: extracting download plan from task")
        try:
            structured_llm = self.llm.with_structured_output(DownloadPlan)
            plan = DownloadPlan.model_validate(
                await structured_llm.ainvoke(
                    [
                        SystemMessage(content=self.EXTRACT_SYSTEM_PROMPT),
                        HumanMessage(content=f"SUPERVISOR TASK:\n{task}"),
                    ]
                )
            )

            identifier, payload = self._build_payload(plan)
            logger.info(
                "downloader_agent: calling /ingest source=%s identifier=%s",
                plan.source,
                identifier,
            )
            result = await ingest_data(payload)

            if not result.get("success", False):
                error = result.get("error") or result.get("detail", "Unknown error")
                return {
                    "worker_results": [
                        f"DOWNLOADER_AGENT ERROR: {error} "
                        f"(source={plan.source}, identifier={identifier})"
                    ],
                    "last_worker_status": "ERROR",
                    "trace": [f"downloader_agent: failed – {plan.source}/{identifier} – {error}"],
                }

            # The stored slug can differ from the source dataset/series id.
            identifier = str(result.get("identifier") or identifier)
            status = result.get("status", "success")
            rows_inserted = result.get("rows_inserted", 0)
            return {
                "worker_results": [
                    f"DOWNLOADER_AGENT SUCCESS: source={plan.source}, "
                    f"identifier={identifier}, rows_inserted={rows_inserted}, "
                    f"status={status}. The data for {identifier} is now stored in "
                    f"Postgres — route back to sql_agent to fetch it."
                ],
                "last_worker_status": "SUCCESS",
                "trace": [
                    f"downloader_agent: {plan.source}/{identifier} – "
                    f"{rows_inserted} rows, status={status}"
                ],
            }
        except Exception as exc:
            logger.exception("downloader_agent: error")
            return {
                "worker_results": [f"DOWNLOADER_AGENT ERROR: {exc}"],
                "last_worker_status": "ERROR",
                "trace": [f"downloader_agent: exception – {exc}"],
            }
