"""Text-only message history for the guardrail and analyst workers."""

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

# Maximum number of recent (user, assistant) turns surfaced to a worker for
# follow-up disambiguation. Three turns is a good balance between context and
# prompt size — the supervisor still has the full history.
WORKER_HISTORY_TURNS = 3


def _message_text(content: Any) -> str:
    """Return the plain-text of a message, tolerating multimodal content.

    A ``HumanMessage`` carrying image attachments has ``content`` as a list of
    OpenAI content-parts (``{"type": "text", ...}`` / ``{"type": "image_url",
    ...}``) rather than a bare string. This concatenates the text parts and
    drops image parts so callers never stringify (and leak) base64 data URIs.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return " ".join(p for p in parts if p)
    return str(content)


def _format_chat_history(messages: list, max_turns: int = WORKER_HISTORY_TURNS) -> str:
    """Render the last ``max_turns`` messages as a compact text block.

    Workers don't see ``state["messages"]`` natively; passing the trailing
    chat turns into their prompts lets them disambiguate follow-ups like
    "now compare with Germany" without the supervisor having to spell that
    out in `isolated_worker_task`.
    """
    if not messages:
        return ""
    trimmed = messages[-max_turns:]
    lines: list[str] = []
    for msg in trimmed:
        if isinstance(msg, HumanMessage):
            lines.append(f"USER: {_message_text(msg.content).strip()}")
        elif isinstance(msg, AIMessage):
            text = _message_text(msg.content).strip()
            if len(text) > 400:
                text = text[:400] + "…"
            lines.append(f"ASSISTANT: {text}")
    if not lines:
        return ""
    return "RECENT CHAT HISTORY (for disambiguating follow-ups):\n" + "\n".join(lines) + "\n\n"
