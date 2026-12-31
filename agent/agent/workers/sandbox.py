"""Workers that generate Plotly charts and Polars tables in the Python sandbox."""

import json

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

from ..schemas import AgentState, PlotlyCodeGeneration, PolarsCodeGeneration
from ..tools import encode_data_for_sandbox, execute_code_in_sandbox
from . import logger


class PlotlyAgent:
    """Worker that generates Plotly code and runs it in the python sandbox."""

    MAX_FIX_ATTEMPTS = 3

    PREAMBLE = """You are a Plotly visualisation expert.

RULES:
- Input data is available as `data` (list of dicts).
- Create a clear, informative chart. Use appropriate chart type.
- Assign the final figure to `fig`. Do NOT call fig.show().
- Use ONLY `plotly.graph_objects` (imported as `go`). Do NOT import or use `plotly.express`.
- Handle possible None/null values gracefully."""

    def __init__(self, llm: ChatOpenAI):
        """Bind the structured-output LLM for code generation."""
        self.llm = llm

    @classmethod
    def _build_plotly_prompt(
        cls,
        task: str,
        columns: list,
        rows_count: int,
        sample: list,
        attempts: list[dict],
    ) -> str:
        history_block = ""
        if attempts:
            parts: list[str] = []
            for i, att in enumerate(attempts, 1):
                parts.append(
                    f"--- Attempt {i} ({att['mode']}) ---\n"
                    f"Code:\n{att['code']}\n"
                    f"Issue:\n{att['issue'][:1500]}"
                )
            history_block = (
                "\n\nPREVIOUS FAILED ATTEMPTS (fix the issues described below):\n"
                + "\n\n".join(parts)
            )

        return f"""{cls.PREAMBLE}

================================================================
RUNTIME STATE for this chart (changes per call):

DATA SCHEMA:
- Columns: {columns}
- Total rows: {rows_count}
- Sample (first 3 rows): {json.dumps(sample, default=str)[:1500]}
{history_block}

YOUR TASK:
{task}"""

    async def ainvoke(self, state: AgentState) -> dict:
        task = state["isolated_worker_task"]
        artifacts = state.get("artifacts", {})
        logger.info("plotly_agent: generating visualization")
        try:
            data = artifacts.get("latest_data") or artifacts.get("latest_table") or {}
            rows = data.get("rows", data.get("records", []))
            if not rows:
                return {
                    "worker_results": ["PLOTLY_AGENT BLOCKED: No data in artifacts to visualise."],
                    "last_worker_status": "BLOCKED",
                    "trace": ["plotly_agent: no data available"],
                }

            columns = data.get("columns", list(rows[0].keys()) if rows else [])
            sample = rows[:3]
            data_b64 = encode_data_for_sandbox(rows)
            structured_llm = self.llm.with_structured_output(PlotlyCodeGeneration)

            attempts: list[dict] = []
            last_issue = ""
            last_code = ""

            for attempt_num in range(1, self.MAX_FIX_ATTEMPTS + 1):
                prompt = self._build_plotly_prompt(
                    task=task,
                    columns=columns,
                    rows_count=len(rows),
                    sample=sample,
                    attempts=attempts,
                )
                gen = PlotlyCodeGeneration.model_validate(
                    await structured_llm.ainvoke([SystemMessage(content=prompt)])
                )
                last_code = gen.plotly_code

                sandbox_code = (
                    "import json, base64\n"
                    "import plotly.graph_objects as go\n\n"
                    f'data = json.loads(base64.b64decode("{data_b64}").decode())\n\n'
                    f"{gen.plotly_code}\n\n"
                    "_figure_json = fig.to_json()\n"
                    "print(json.dumps({'figure_json': _figure_json}))\n"
                )

                result = await execute_code_in_sandbox(sandbox_code)

                if not result.get("success"):
                    last_issue = (result.get("stderr") or "").strip()
                    attempts.append(
                        {
                            "code": gen.plotly_code,
                            "issue": f"sandbox error: {last_issue}",
                            "mode": "sandbox-error",
                        }
                    )
                    logger.info(
                        "plotly_agent: attempt %d sandbox failed — %s",
                        attempt_num,
                        last_issue[:120],
                    )
                    continue

                try:
                    sandbox_payload = json.loads(result["stdout"])
                    figure_json = str(sandbox_payload["figure_json"])
                except Exception as parse_exc:
                    last_issue = f"could not parse sandbox output: {parse_exc}"
                    attempts.append(
                        {
                            "code": gen.plotly_code,
                            "issue": last_issue,
                            "mode": "sandbox-output",
                        }
                    )
                    continue

                logger.info(
                    "plotly_agent: chart '%s' generated on attempt %d",
                    gen.title,
                    attempt_num,
                )
                return {
                    "worker_results": [
                        f"PLOTLY_AGENT SUCCESS: chart '{gen.title}' generated "
                        f"on attempt {attempt_num}."
                    ],
                    "artifacts": {
                        "latest_plotly": {
                            "figure_json": figure_json,
                            "title": gen.title,
                        }
                    },
                    "last_worker_status": "SUCCESS",
                    "trace": [
                        f"plotly_agent: chart '{gen.title}' generated (attempt {attempt_num})"
                    ],
                }

            return {
                "worker_results": [
                    f"PLOTLY_AGENT ERROR: all {self.MAX_FIX_ATTEMPTS} sandbox "
                    f"attempts failed.\nLast issue: "
                    f"{last_issue[:1500]}\nLast code:\n{last_code}"
                ],
                "last_worker_status": "ERROR",
                "trace": [
                    f"plotly_agent: failed after {self.MAX_FIX_ATTEMPTS} "
                    f"attempts – {last_issue[:120]}"
                ],
            }
        except Exception as exc:
            logger.exception("plotly_agent: error")
            return {
                "worker_results": [f"PLOTLY_AGENT ERROR: {exc}"],
                "last_worker_status": "ERROR",
                "trace": [f"plotly_agent: exception – {exc}"],
            }


class TableAgent:
    """Worker that transforms tabular data via LLM-generated Polars snippets."""

    MAX_FIX_ATTEMPTS = 3

    PREAMBLE = """You are a senior data engineer using the Python `polars` library.

RULES:
- Write clean, idiomatic Polars code (pl.col, select, with_columns, group_by, agg…).
- `import polars as pl` and the DataFrame `df` already exist – do NOT recreate them.
- Assign the final transformed DataFrame to `result_df`.
- Do NOT use pandas."""

    def __init__(self, llm: ChatOpenAI):
        """Bind the structured-output LLM for Polars code generation."""
        self.llm = llm

    @classmethod
    def _build_polars_prompt(
        cls,
        task: str,
        schema_lines: str,
        columns: list,
        rows_count: int,
        attempts: list[dict],
    ) -> str:
        history_block = ""
        if attempts:
            parts: list[str] = []
            for i, att in enumerate(attempts, 1):
                parts.append(
                    f"--- Attempt {i} ---\n"
                    f"Code:\n{att['code']}\n"
                    f"Sandbox stderr:\n{att['stderr'][:1500]}"
                )
            history_block = (
                "\n\nPREVIOUS FAILED ATTEMPTS (study the tracebacks and fix them):\n"
                + "\n\n".join(parts)
            )

        return f"""{cls.PREAMBLE}

================================================================
RUNTIME STATE for this transform (changes per call):

INPUT DATA SCHEMA (variable: `df`):
{schema_lines}

Columns: {columns}
Total rows: {rows_count}
{history_block}

YOUR TASK:
{task}"""

    async def ainvoke(self, state: AgentState) -> dict:
        task = state["isolated_worker_task"]
        artifacts = state.get("artifacts", {})
        logger.info("table_agent: starting data transformation")
        try:
            data = artifacts.get("latest_data") or artifacts.get("latest_table") or {}
            rows = data.get("rows", data.get("records", []))
            if not rows:
                return {
                    "worker_results": ["TABLE_AGENT BLOCKED: No input data in artifacts."],
                    "last_worker_status": "BLOCKED",
                    "trace": ["table_agent: no data available"],
                }

            columns = data.get("columns", list(rows[0].keys()))
            sample_row = rows[0]
            schema_lines = "\n".join(f"  - {k}: {type(v).__name__}" for k, v in sample_row.items())
            data_b64 = encode_data_for_sandbox(rows)
            structured_llm = self.llm.with_structured_output(PolarsCodeGeneration)

            attempts: list[dict] = []
            last_error = ""
            last_code = ""

            for attempt_num in range(1, self.MAX_FIX_ATTEMPTS + 1):
                prompt = self._build_polars_prompt(
                    task=task,
                    schema_lines=schema_lines,
                    columns=columns,
                    rows_count=len(rows),
                    attempts=attempts,
                )
                gen = PolarsCodeGeneration.model_validate(
                    await structured_llm.ainvoke([SystemMessage(content=prompt)])
                )
                last_code = gen.polars_code

                sandbox_code = (
                    "import json, base64\n"
                    "import polars as pl\n\n"
                    f'_raw = json.loads(base64.b64decode("{data_b64}").decode())\n'
                    "df = pl.DataFrame(_raw)\n\n"
                    f"{gen.polars_code}\n\n"
                    'print(json.dumps({"columns": result_df.columns, '
                    '"rows": result_df.to_dicts(), '
                    '"row_count": result_df.height}, default=str))\n'
                )

                result = await execute_code_in_sandbox(sandbox_code)

                if result.get("success"):
                    parsed = json.loads(result["stdout"])
                    logger.info(
                        "table_agent: %d rows on attempt %d",
                        parsed["row_count"],
                        attempt_num,
                    )
                    return {
                        "worker_results": [
                            f"TABLE_AGENT SUCCESS: {parsed['row_count']} rows, "
                            f"columns={parsed['columns']} (attempt {attempt_num})."
                        ],
                        "artifacts": {
                            "latest_data": {
                                "rows": parsed["rows"],
                                "columns": parsed["columns"],
                                "row_count": parsed["row_count"],
                                "truncated": False,
                                "query": f"[polars transformation] {task[:100]}",
                            }
                        },
                        "last_worker_status": "SUCCESS",
                        "trace": [
                            f"table_agent: {parsed['row_count']} rows, "
                            f"cols={parsed['columns']} (attempt {attempt_num})"
                        ],
                    }

                last_error = (result.get("stderr") or "").strip()
                attempts.append({"code": gen.polars_code, "stderr": last_error})
                logger.info(
                    "table_agent: attempt %d failed — %s",
                    attempt_num,
                    last_error[:120],
                )

            return {
                "worker_results": [
                    f"TABLE_AGENT ERROR: all {self.MAX_FIX_ATTEMPTS} sandbox "
                    f"attempts failed.\nLast stderr: {last_error[:1500]}\n"
                    f"Last code:\n{last_code}"
                ],
                "last_worker_status": "ERROR",
                "trace": [
                    f"table_agent: failed after {self.MAX_FIX_ATTEMPTS} "
                    f"attempts – {last_error[:120]}"
                ],
            }
        except Exception as exc:
            logger.exception("table_agent: error")
            return {
                "worker_results": [f"TABLE_AGENT ERROR: {exc}"],
                "last_worker_status": "ERROR",
                "trace": [f"table_agent: exception – {exc}"],
            }
