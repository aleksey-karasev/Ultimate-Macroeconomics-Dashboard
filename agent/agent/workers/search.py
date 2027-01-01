"""News retrieval and web search workers."""

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

from ..history import _format_chat_history
from ..schemas import AgentState, RAGSearchPlan, WebSearchPlan
from ..tools import get_news_topics, search_qdrant_news, web_search
from . import logger


class RAGAgent:
    """Worker that searches the Qdrant news corpus for the supervisor's question."""

    PREAMBLE = """You are a news-retrieval specialist.
You plan semantic search queries against a Qdrant vector database of news articles."""

    def __init__(self, llm: ChatOpenAI):
        """Bind the structured-output LLM for search-plan generation."""
        self.llm = llm

    async def ainvoke(self, state: AgentState) -> dict:
        task = state["isolated_worker_task"]
        chat_history_block = _format_chat_history(list(state.get("messages", [])))
        logger.info("rag_agent: starting news search")
        try:
            topics = get_news_topics()
            system_prompt = f"""{self.PREAMBLE}

AVAILABLE TOPICS: {topics}
AVAILABLE SENTIMENTS: positive, negative

================================================================
RUNTIME STATE (changes per call):
{chat_history_block}YOUR TASK:
{task}"""

            structured_llm = self.llm.with_structured_output(RAGSearchPlan)
            plan = RAGSearchPlan.model_validate(
                await structured_llm.ainvoke([SystemMessage(content=system_prompt)])
            )

            logger.info("rag_agent: searching for '%s'", plan.search_query[:80])
            result = await search_qdrant_news(
                query=plan.search_query,
                topic_filter=plan.topic_filter,
                sentiment_filter=plan.sentiment_filter,
                top_k=plan.top_k,
            )

            articles = result.get("articles", [])
            if not articles:
                msg = result.get("error") or result.get("message") or "No articles found."
                logger.info("rag_agent: %s", msg)
                status = "ERROR" if result.get("error") else "EMPTY"
                return {
                    "worker_results": [f"RAG_AGENT {status}: {msg}"],
                    "last_worker_status": status,
                    "trace": [f"rag_agent: {msg}"],
                }

            summaries: list[str] = []
            for i, art in enumerate(articles, 1):
                url = art.get("url", "")
                url_line = f"   URL: {url}" if url else "   URL: N/A"
                summaries.append(
                    f"{i}. [{art.get('topic', '')}|{art.get('sentiment', '')}] "
                    f"{art.get('title', '(no title)')}\n"
                    f"{url_line}\n"
                    f"   Source: {art.get('source', '')} | Published: {art.get('published', '')}\n"
                    f"   {(art.get('text', '') or '')[:400]}"
                )

            logger.info("rag_agent: found %d articles", len(articles))
            return {
                "worker_results": [
                    f"RAG_AGENT SUCCESS: {len(articles)} articles found.\n"
                    + "\n---\n".join(summaries)
                ],
                "artifacts": {"latest_rag_results": articles},
                "last_worker_status": "SUCCESS",
                "trace": [f"rag_agent: {len(articles)} articles for '{plan.search_query[:80]}'"],
            }
        except Exception as exc:
            logger.exception("rag_agent: error")
            return {
                "worker_results": [f"RAG_AGENT ERROR: {exc}"],
                "last_worker_status": "ERROR",
                "trace": [f"rag_agent: exception – {exc}"],
            }


class WebSearchAgent:
    """DuckDuckGo fallback worker for questions outside the RAG / SQL surfaces."""

    PREAMBLE = """You are a web-research specialist.
Generate 1-3 focused search queries to find information on the internet."""

    def __init__(self, llm: ChatOpenAI):
        """Bind the structured-output LLM for search-query generation."""
        self.llm = llm

    async def ainvoke(self, state: AgentState) -> dict:
        task = state["isolated_worker_task"]
        chat_history_block = _format_chat_history(list(state.get("messages", [])))
        logger.info("web_search: starting internet search")
        try:
            system_prompt = f"""{self.PREAMBLE}

================================================================
RUNTIME STATE (changes per call):
{chat_history_block}YOUR TASK:
{task}"""

            structured_llm = self.llm.with_structured_output(WebSearchPlan)
            plan = WebSearchPlan.model_validate(
                await structured_llm.ainvoke([SystemMessage(content=system_prompt)])
            )

            result = await web_search(plan.search_queries)
            logger.info("web_search: queries=%s", plan.search_queries)

            hits = result.get("results", [])
            if not hits:
                error_msg = result.get("error", "No results found.")
                status = "ERROR" if result.get("error") else "EMPTY"
                return {
                    "worker_results": [f"WEB_SEARCH {status}: {error_msg}"],
                    "last_worker_status": status,
                    "trace": [f"web_search: {error_msg}"],
                }

            summaries: list[str] = []
            for h in hits:
                summaries.append(
                    f"- {h.get('title', '')}\n  {h.get('body', '')}\n  {h.get('href', '')}"
                )

            return {
                "worker_results": [
                    f"WEB_SEARCH SUCCESS: {len(hits)} results.\n" + "\n".join(summaries)
                ],
                "artifacts": {"latest_web_results": hits},
                "last_worker_status": "SUCCESS",
                "trace": [f"web_search: {len(hits)} results for {plan.search_queries}"],
            }
        except Exception as exc:
            logger.exception("web_search: error")
            return {
                "worker_results": [f"WEB_SEARCH ERROR: {exc}"],
                "last_worker_status": "ERROR",
                "trace": [f"web_search: exception – {exc}"],
            }
