"""Conversational responses for the analyst supervisor."""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..history import _format_chat_history
from ..schemas import AgentState, ChatSynthesis
from . import logger


class ChatAgent:
    """Worker that turns accumulated worker results into a final markdown answer."""

    PREAMBLE = (
        "You are a helpful macroeconomic analyst assistant. "
        "Synthesise information, explain economic concepts, or provide "
        "conversational responses. Use markdown formatting. "
        "Be concise but thorough. "
        "For mathematical expressions, use Streamlit-compatible "
        "markdown math syntax: inline as `$expr$` and block as "
        "`$$expr$$`. Never use `\\(...\\)` or `\\[...\\]` delimiters — "
        "they will not render in the chat UI."
    )

    def __init__(self, llm: ChatOpenAI):
        """Bind the structured-output LLM for the final synthesis."""
        self.llm = llm

    async def ainvoke(self, state: AgentState) -> dict:
        task = state["isolated_worker_task"]
        chat_history_block = _format_chat_history(list(state.get("messages", [])))
        logger.info("chat_agent: synthesising response")
        try:
            user_prompt = f"{chat_history_block}USER TASK (from the supervisor):\n{task}"

            structured_llm = self.llm.with_structured_output(ChatSynthesis)
            synthesis = ChatSynthesis.model_validate(
                await structured_llm.ainvoke(
                    [
                        SystemMessage(content=self.PREAMBLE),
                        HumanMessage(content=user_prompt),
                    ]
                )
            )

            return {
                "worker_results": [f"CHAT_AGENT: {synthesis.response}"],
                "last_worker_status": "SUCCESS",
                "trace": [f"chat_agent: synthesised response ({len(synthesis.response)} chars)"],
            }
        except Exception as exc:
            logger.exception("chat_agent: error")
            return {
                "worker_results": [f"CHAT_AGENT ERROR: {exc}"],
                "last_worker_status": "ERROR",
                "trace": [f"chat_agent: exception – {exc}"],
            }
