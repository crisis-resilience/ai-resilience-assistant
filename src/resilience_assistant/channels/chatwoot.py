from __future__ import annotations

from typing import Any
import httpx
from resilience_assistant.config import Settings
from resilience_assistant.workflow.engine import InterviewEngine, TurnResponse


class ChatwootAdapter:
    """
    Integrates the Python interview engine with Chatwoot Community Edition (MIT core)
    over WhatsApp Cloud API, Telegram and web chat.
    Each conversation is owned either by the bot ('pending' status in Chatwoot) or
    by a human facilitator/duty officer ('open' status in Chatwoot).
    """

    def __init__(self, engine: InterviewEngine, settings: Settings | None = None) -> None:
        self.engine = engine
        self.settings = settings or engine.settings

    def handle_webhook(self, payload: dict[str, Any]) -> dict[str, Any]:
        event = payload.get("event")
        if event != "message_created":
            return {"ignored": True, "reason": f"event={event}"}

        msg_type = payload.get("message_type")
        if msg_type not in ("incoming", 0):
            return {"ignored": True, "reason": "not_incoming_user_message"}

        conversation = payload.get("conversation") or {}
        conv_status = conversation.get("status", "pending")
        # Never interrupt a chat already handed over to a human agent ('open')
        if conv_status == "open":
            return {"ignored": True, "reason": "owned_by_human_agent"}

        conv_id = conversation.get("id") or payload.get("id")
        if conv_id is None:
            return {"ignored": True, "reason": "missing_conversation_id"}

        session_id = f"cw-{conv_id}"
        content = (payload.get("content") or "").strip()
        if not content:
            return {"ignored": True, "reason": "empty_content"}

        turn = self.engine.process_message(session_id=session_id, user_message=content)

        if self.settings.chatwoot_api_token and self.settings.chatwoot_api_token != "replace-with-chatwoot-bot-token":
            self._send_chatwoot_reply(int(conv_id), turn)
            if turn.handed_over_to_human or turn.awaiting_human_approval:
                self._toggle_human_open_status(int(conv_id))

        return {
            "ignored": False,
            "session_id": session_id,
            "stage": turn.stage,
            "reply_text": turn.reply_text,
            "quick_reply_buttons": turn.quick_reply_buttons,
            "handed_over_to_human": turn.handed_over_to_human,
            "awaiting_human_approval": turn.awaiting_human_approval,
        }

    def _send_chatwoot_reply(self, conversation_id: int, turn: TurnResponse) -> None:
        base = self.settings.chatwoot_base_url.rstrip("/")
        acct = self.settings.chatwoot_account_id
        url = f"{base}/api/v1/accounts/{acct}/conversations/{conversation_id}/messages"
        headers = {"api_access_token": self.settings.chatwoot_api_token}

        body: dict[str, Any] = {
            "content": turn.reply_text,
            "message_type": "outgoing",
            "private": False,
        }
        if turn.quick_reply_buttons:
            body["content_type"] = "input_select"
            body["content_attributes"] = {
                "items": [{"title": b, "value": b} for b in turn.quick_reply_buttons]
            }

        with httpx.Client(timeout=10.0) as client:
            client.post(url, json=body, headers=headers)

    def _toggle_human_open_status(self, conversation_id: int) -> None:
        base = self.settings.chatwoot_base_url.rstrip("/")
        acct = self.settings.chatwoot_account_id
        url = f"{base}/api/v1/accounts/{acct}/conversations/{conversation_id}/toggle_status"
        headers = {"api_access_token": self.settings.chatwoot_api_token}
        with httpx.Client(timeout=10.0) as client:
            client.post(url, json={"status": "open"}, headers=headers)
