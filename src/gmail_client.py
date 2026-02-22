"""Gmail API wrapper — handles OAuth2, message fetching, sending, and archiving."""

from __future__ import annotations

import base64
import logging
import os
from datetime import datetime, timezone
from email.mime.text import MIMEText

from src.constants import AgentConfig, GmailMessage, SendResult

logger = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/gmail.modify",
]


def _extract_header(headers: list[dict], name: str) -> str:
    """Extract a header value from Gmail API headers list."""
    for h in headers:
        if h["name"].lower() == name.lower():
            return h["value"]
    return ""


def _extract_body_text(payload: dict) -> str:
    """Extract plain text body from Gmail message payload."""
    # Simple single-part message
    if payload.get("mimeType") == "text/plain" and payload.get("body", {}).get("data"):
        return base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="replace")

    # Multipart message — look for text/plain part
    for part in payload.get("parts", []):
        if part.get("mimeType") == "text/plain" and part.get("body", {}).get("data"):
            return base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", errors="replace")
        # Nested multipart
        if part.get("parts"):
            for subpart in part["parts"]:
                if subpart.get("mimeType") == "text/plain" and subpart.get("body", {}).get("data"):
                    return base64.urlsafe_b64decode(subpart["body"]["data"]).decode("utf-8", errors="replace")

    # Fallback: try text/html and strip tags
    for part in payload.get("parts", []):
        if part.get("mimeType") == "text/html" and part.get("body", {}).get("data"):
            import re
            html = base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", errors="replace")
            text = re.sub(r"<[^>]+>", "", html)
            text = re.sub(r"\s+", " ", text).strip()
            return text

    return ""


def _parse_email_address(raw: str) -> tuple[str | None, str]:
    """Parse 'Name <email>' into (name, email)."""
    import re
    match = re.match(r"^(.*?)\s*<(.+?)>$", raw)
    if match:
        name = match.group(1).strip().strip('"')
        return (name if name else None, match.group(2))
    return (None, raw.strip())


class GmailClient:
    def __init__(self, config: AgentConfig):
        """Initialize Gmail API client using OAuth2 credentials."""
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        creds = Credentials(
            token=None,
            refresh_token=os.getenv("GOOGLE_REFRESH_TOKEN"),
            token_uri="https://oauth2.googleapis.com/token",
            client_id=os.getenv("GOOGLE_CLIENT_ID"),
            client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
            scopes=SCOPES,
        )
        creds.refresh(Request())
        self._service = build("gmail", "v1", credentials=creds)
        self._operator_email = config.operator.email

    async def get_new_messages(self, since: datetime | None = None) -> list[GmailMessage]:
        """Fetch unread messages from inbox."""
        query = "is:unread in:inbox"
        if since:
            # Gmail uses epoch seconds for after: filter
            epoch = int(since.timestamp())
            query += f" after:{epoch}"

        try:
            results = (
                self._service.users()
                .messages()
                .list(userId="me", q=query, maxResults=50)
                .execute()
            )
        except Exception:
            logger.exception("Failed to list Gmail messages")
            raise

        messages_data = results.get("messages", [])
        if not messages_data:
            return []

        gmail_messages = []
        for msg_ref in messages_data:
            try:
                msg = (
                    self._service.users()
                    .messages()
                    .get(userId="me", id=msg_ref["id"], format="full")
                    .execute()
                )

                headers = msg.get("payload", {}).get("headers", [])
                from_raw = _extract_header(headers, "From")
                from_name, from_email = _parse_email_address(from_raw)
                to_raw = _extract_header(headers, "To")
                _, to_email = _parse_email_address(to_raw)
                subject = _extract_header(headers, "Subject")
                body_text = _extract_body_text(msg.get("payload", {}))

                # Parse internal date (epoch ms)
                internal_date = msg.get("internalDate", "0")
                received_at = datetime.fromtimestamp(
                    int(internal_date) / 1000, tz=timezone.utc
                )

                gmail_messages.append(
                    GmailMessage(
                        message_id=msg["id"],
                        thread_id=msg["threadId"],
                        from_email=from_email,
                        from_name=from_name,
                        to_email=to_email,
                        subject=subject,
                        body_text=body_text,
                        received_at=received_at,
                        labels=msg.get("labelIds", []),
                    )
                )
            except Exception:
                logger.exception("Failed to fetch message %s", msg_ref["id"])
                continue

        return gmail_messages

    async def send_email(
        self,
        to: str,
        subject: str,
        body: str,
        thread_id: str | None = None,
    ) -> SendResult:
        """Send an email. If thread_id is provided, sends as a reply in that thread."""
        try:
            message = MIMEText(body)
            message["to"] = to
            message["from"] = self._operator_email
            message["subject"] = subject

            if thread_id:
                # Add threading headers
                message["In-Reply-To"] = thread_id
                message["References"] = thread_id

            raw = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")
            send_body: dict = {"raw": raw}
            if thread_id:
                send_body["threadId"] = thread_id

            result = (
                self._service.users()
                .messages()
                .send(userId="me", body=send_body)
                .execute()
            )

            return SendResult(
                message_id=result["id"],
                thread_id=result.get("threadId", ""),
                success=True,
            )
        except Exception as e:
            logger.exception("Failed to send email to %s", to)
            return SendResult(
                message_id="",
                thread_id=thread_id or "",
                success=False,
                error=str(e),
            )

    async def get_thread(self, thread_id: str) -> list[GmailMessage]:
        """Get all messages in a Gmail thread."""
        try:
            thread = (
                self._service.users()
                .threads()
                .get(userId="me", id=thread_id, format="full")
                .execute()
            )

            messages = []
            for msg in thread.get("messages", []):
                headers = msg.get("payload", {}).get("headers", [])
                from_raw = _extract_header(headers, "From")
                from_name, from_email = _parse_email_address(from_raw)
                to_raw = _extract_header(headers, "To")
                _, to_email = _parse_email_address(to_raw)
                subject = _extract_header(headers, "Subject")
                body_text = _extract_body_text(msg.get("payload", {}))

                internal_date = msg.get("internalDate", "0")
                received_at = datetime.fromtimestamp(
                    int(internal_date) / 1000, tz=timezone.utc
                )

                messages.append(
                    GmailMessage(
                        message_id=msg["id"],
                        thread_id=msg["threadId"],
                        from_email=from_email,
                        from_name=from_name,
                        to_email=to_email,
                        subject=subject,
                        body_text=body_text,
                        received_at=received_at,
                        labels=msg.get("labelIds", []),
                    )
                )
            return messages
        except Exception:
            logger.exception("Failed to fetch thread %s", thread_id)
            raise

    async def archive_message(self, message_id: str) -> None:
        """Remove INBOX label from a message (archive it)."""
        try:
            self._service.users().messages().modify(
                userId="me",
                id=message_id,
                body={"removeLabelIds": ["INBOX"]},
            ).execute()
        except Exception:
            logger.exception("Failed to archive message %s", message_id)
