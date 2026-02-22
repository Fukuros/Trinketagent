"""Shared constants, enums, configuration loader, and data models."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path

import yaml
from dotenv import load_dotenv


class BrandStatus(str, Enum):
    QUEUED = "queued"
    CONTACTED = "contacted"
    AWAITING_REPLY = "awaiting_reply"
    IN_CONVERSATION = "in_conversation"
    COMPLETE = "complete"
    DEAD = "dead"


class ReplyClassification(str, Enum):
    AUTO_RESPONSE = "auto_response"
    NOREPLY = "noreply"
    HUMAN_POSITIVE = "human_positive"
    HUMAN_QUESTION = "human_question"
    OFFER = "offer"
    MARKETING = "marketing"
    WEIRD = "weird"
    LEGAL_OR_SENSITIVE = "legal_or_sensitive"


class DiscordTier(int, Enum):
    FYI = 1
    HEADS_UP = 2
    ESCALATION = 3


class AgentMode(str, Enum):
    LIVE = "live"
    DRY_RUN = "dry_run"
    PAUSED = "paused"


@dataclass
class OperatorProfile:
    name: str
    email: str
    shipping_address: str
    interests: list[str]
    tone_description: str
    timezone: str


@dataclass
class AgentConfig:
    mode: AgentMode
    daily_send_cap: int
    outbound_interval_min: int
    outbound_interval_max: int
    inbox_poll_interval: int
    reply_delay_min: int
    reply_delay_max: int
    work_start_hour: int
    work_end_hour: int
    max_thread_depth: int
    dead_after_days: int
    anthropic_model: str
    discord_webhook_url: str
    operator: OperatorProfile


# --- Data Models ---


@dataclass
class Brand:
    id: int
    name: str
    category: str | None
    contact_email: str
    website: str | None
    products_owned: list[str]
    why_i_like_them: str | None
    notes: str | None
    status: BrandStatus
    contacted_at: datetime | None
    last_reply_at: datetime | None
    thread_gmail_id: str | None


@dataclass
class EmailThread:
    id: int
    brand_id: int
    gmail_message_id: str
    gmail_thread_id: str
    direction: str
    subject: str | None
    body_text: str | None
    classification: ReplyClassification | None
    sent_at: datetime | None


@dataclass
class QueuedReply:
    id: int
    brand_id: int
    gmail_thread_id: str
    reply_body: str
    subject: str | None
    scheduled_send_at: datetime


@dataclass
class DailyLog:
    date: str
    brands_contacted: int
    replies_sent: int
    replies_received: int
    offers_received: int
    escalations: int
    brands_marked_dead: int
    coupon_codes: list[str]


@dataclass
class ComposedEmail:
    subject: str
    body: str
    needs_escalation: bool = False
    escalation_reason: str | None = None


@dataclass
class GmailMessage:
    message_id: str
    thread_id: str
    from_email: str
    from_name: str | None
    to_email: str
    subject: str
    body_text: str
    received_at: datetime
    labels: list[str] = field(default_factory=list)


@dataclass
class SendResult:
    message_id: str
    thread_id: str
    success: bool
    error: str | None = None


@dataclass
class ClassificationResult:
    classification: ReplyClassification
    confidence: float
    reasoning: str
    extracted_values: list[ExtractedValue]


@dataclass
class ExtractedValue:
    value_type: str
    value: str


@dataclass
class InboxCheckResult:
    messages_processed: int
    replies_queued: int
    escalations: int
    offers_received: int
    archived: int


def _resolve_env_vars(value: str) -> str:
    """Resolve ${VAR} patterns in config values from environment."""
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        env_var = value[2:-1]
        return os.getenv(env_var, "")
    return value


def load_config(path: str = "config.yaml") -> AgentConfig:
    """Load and validate config from YAML file."""
    load_dotenv()

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    mode = AgentMode(raw.get("mode", "dry_run"))
    schedule = raw.get("schedule", {})
    limits = raw.get("limits", {})
    llm = raw.get("llm", {})
    discord = raw.get("discord", {})
    op = raw.get("operator", {})

    timezone = schedule.get("timezone", "America/New_York")

    operator = OperatorProfile(
        name=op.get("name", ""),
        email=op.get("email", ""),
        shipping_address=op.get("shipping_address", ""),
        interests=op.get("interests", []),
        tone_description=op.get("tone_description", ""),
        timezone=timezone,
    )

    webhook_url = _resolve_env_vars(discord.get("webhook_url", ""))

    return AgentConfig(
        mode=mode,
        daily_send_cap=limits.get("daily_send_cap", 15),
        outbound_interval_min=limits.get("outbound_interval_min", 20),
        outbound_interval_max=limits.get("outbound_interval_max", 40),
        inbox_poll_interval=limits.get("inbox_poll_interval", 15),
        reply_delay_min=limits.get("reply_delay_min", 30),
        reply_delay_max=limits.get("reply_delay_max", 120),
        work_start_hour=schedule.get("work_start_hour", 8),
        work_end_hour=schedule.get("work_end_hour", 17),
        max_thread_depth=limits.get("max_thread_depth", 5),
        dead_after_days=limits.get("dead_after_days", 30),
        anthropic_model=llm.get("model", "claude-sonnet-4-20250514"),
        discord_webhook_url=webhook_url,
        operator=operator,
    )
