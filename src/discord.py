"""Discord Notifier — sends formatted webhook notifications to operator's Discord."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime

import aiohttp
from zoneinfo import ZoneInfo

from src.constants import (
    AgentConfig,
    Brand,
    DailyLog,
    DiscordTier,
    ExtractedValue,
    GmailMessage,
)

logger = logging.getLogger(__name__)

TIER_COLORS = {
    DiscordTier.FYI: 0x2ECC71,
    DiscordTier.HEADS_UP: 0xF1C40F,
    DiscordTier.ESCALATION: 0xE74C3C,
}

TIER_PREFIXES = {
    DiscordTier.FYI: "FYI",
    DiscordTier.HEADS_UP: "Heads Up",
    DiscordTier.ESCALATION: "ACTION NEEDED",
}

# Discord limits
MAX_FIELD_VALUE = 1024
MAX_DESCRIPTION = 4096
MAX_SENDS_PER_MINUTE = 5


def _truncate(text: str, max_len: int) -> str:
    """Truncate text to max_len, adding ellipsis if truncated."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


class DiscordNotifier:
    def __init__(self, config: AgentConfig):
        """Initialize with webhook URL from config."""
        self._webhook_url = config.discord_webhook_url
        self._tz = ZoneInfo(config.operator.timezone)
        self._send_timestamps: list[float] = []

    async def _rate_limit_wait(self) -> None:
        """Enforce max sends per minute."""
        now = asyncio.get_event_loop().time()
        # Remove timestamps older than 60 seconds
        self._send_timestamps = [
            ts for ts in self._send_timestamps if now - ts < 60
        ]
        if len(self._send_timestamps) >= MAX_SENDS_PER_MINUTE:
            wait_time = 60 - (now - self._send_timestamps[0])
            if wait_time > 0:
                logger.info("Discord rate limit: waiting %.1fs", wait_time)
                await asyncio.sleep(wait_time)

    def _footer_timestamp(self) -> str:
        """Return formatted timestamp in operator timezone."""
        now = datetime.now(self._tz)
        return now.strftime("FreeAgent | %b %d, %Y %-I:%M %p %Z")

    async def send(
        self,
        tier: DiscordTier,
        title: str,
        description: str,
        fields: dict[str, str] | None = None,
        brand_name: str | None = None,
        thread_summary: str | None = None,
        raw_email_body: str | None = None,
    ) -> bool:
        """Send a Discord webhook notification. Returns True on success."""
        if not self._webhook_url:
            logger.warning("Discord webhook URL not configured, skipping notification")
            return False

        try:
            await self._rate_limit_wait()

            embed: dict = {
                "title": f"{TIER_PREFIXES[tier]}: {title}",
                "description": _truncate(description, MAX_DESCRIPTION),
                "color": TIER_COLORS[tier],
                "footer": {"text": self._footer_timestamp()},
                "timestamp": datetime.utcnow().isoformat() + "Z",
            }

            embed_fields = []

            if brand_name:
                embed_fields.append(
                    {"name": "Brand", "value": brand_name, "inline": True}
                )

            if fields:
                for name, value in fields.items():
                    embed_fields.append(
                        {
                            "name": name,
                            "value": _truncate(str(value), MAX_FIELD_VALUE),
                            "inline": len(str(value)) < 100,
                        }
                    )

            if thread_summary:
                embed_fields.append(
                    {
                        "name": "Thread Context",
                        "value": _truncate(thread_summary, MAX_FIELD_VALUE),
                    }
                )

            if raw_email_body:
                embed_fields.append(
                    {
                        "name": "Full Message",
                        "value": _truncate(raw_email_body, MAX_FIELD_VALUE),
                    }
                )

            if embed_fields:
                embed["fields"] = embed_fields

            payload = {"embeds": [embed]}

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self._webhook_url, json=payload
                ) as resp:
                    if resp.status >= 400:
                        body = await resp.text()
                        logger.error(
                            "Discord webhook error %d: %s", resp.status, body
                        )
                        return False

            self._send_timestamps.append(asyncio.get_event_loop().time())
            return True

        except Exception:
            logger.exception("Failed to send Discord notification")
            return False

    # --- Convenience methods ---

    async def shift_start(self, stats: dict) -> None:
        """Tier 1 notification at start of work day."""
        queued = stats.get("queued", 0)
        pending = stats.get("pending_replies", 0)
        in_convo = stats.get("in_conversation", 0)
        cap = stats.get("daily_cap", 15)

        await self.send(
            tier=DiscordTier.FYI,
            title="Starting Shift",
            description=(
                f"Queued: {queued} brands | Pending replies: {pending} | "
                f"In conversation: {in_convo}\nToday's cap: {cap} sends"
            ),
        )

    async def shift_end(self, log: DailyLog) -> None:
        """Tier 1 notification at end of work day."""
        await self.send(
            tier=DiscordTier.FYI,
            title="Shift Complete",
            description=(
                f"Emails sent: {log.brands_contacted} | Replies handled: {log.replies_sent}\n"
                f"Offers received: {log.offers_received} | Escalations: {log.escalations}\n"
                f"Brands marked dead: {log.brands_marked_dead}"
            ),
            fields=(
                {"Coupon Codes": ", ".join(log.coupon_codes)}
                if log.coupon_codes
                else None
            ),
        )

    async def weekly_rollup(self, stats: dict) -> None:
        """Tier 1 weekly summary."""
        contacted = stats.get("brands_contacted", 0)
        replies = stats.get("replies_received", 0)
        reply_rate = (
            f"{(replies / contacted * 100):.0f}%" if contacted > 0 else "N/A"
        )
        offers = stats.get("offers_received", 0)

        await self.send(
            tier=DiscordTier.FYI,
            title="Weekly Rollup",
            description=(
                f"Brands contacted: {contacted} | Reply rate: {reply_rate}\n"
                f"Offers: {offers} | Escalations: {stats.get('escalations', 0)}"
            ),
        )

    async def offer_received(
        self,
        brand: Brand,
        message_summary: str,
        extracted_values: list[ExtractedValue],
    ) -> None:
        """Tier 2 notification when a brand offers to send something."""
        values_str = ""
        if extracted_values:
            values_str = "\n".join(
                f"- {v.value_type}: {v.value}" for v in extracted_values
            )

        fields = {"Their Message": message_summary}
        if values_str:
            fields["Extracted Values"] = values_str

        await self.send(
            tier=DiscordTier.HEADS_UP,
            title=f"Offer from {brand.name}",
            description="They want to send you something! Auto-replied with your address.",
            fields=fields,
            brand_name=brand.name,
        )

    async def coupon_received(self, brand: Brand, codes: list[str]) -> None:
        """Tier 2 notification when coupon codes are extracted."""
        await self.send(
            tier=DiscordTier.HEADS_UP,
            title=f"Coupon from {brand.name}",
            description=f"Code(s): {', '.join(codes)}",
            brand_name=brand.name,
        )

    async def brand_went_dead(self, brand: Brand, reason: str) -> None:
        """Tier 2 notification when a brand conversation dies."""
        await self.send(
            tier=DiscordTier.HEADS_UP,
            title=f"Brand Dead: {brand.name}",
            description=f"Reason: {reason}",
            brand_name=brand.name,
        )

    async def escalate_weird(self, brand: Brand, message: GmailMessage) -> None:
        """Tier 3 escalation for unclassifiable messages."""
        await self.send(
            tier=DiscordTier.ESCALATION,
            title=f"Weird Reply from {brand.name}",
            description="Not sure how to handle this reply. NOT replying.",
            brand_name=brand.name,
            raw_email_body=message.body_text,
            fields={"From": message.from_email, "Subject": message.subject},
        )

    async def escalate_legal(self, brand: Brand, message: GmailMessage) -> None:
        """Tier 3 escalation for legal/sensitive content."""
        await self.send(
            tier=DiscordTier.ESCALATION,
            title=f"Legal Content from {brand.name}",
            description=(
                "They sent what looks like an influencer agreement or contract.\n"
                "NOT replying. Handle manually."
            ),
            brand_name=brand.name,
            raw_email_body=message.body_text,
            fields={"From": message.from_email, "Subject": message.subject},
        )

    async def escalate_question(self, brand: Brand, question_summary: str) -> None:
        """Tier 3 escalation when brand asked something the agent can't answer."""
        await self.send(
            tier=DiscordTier.ESCALATION,
            title=f"Can't Answer Question from {brand.name}",
            description=(
                f"They asked: \"{question_summary}\"\n"
                "Replied with \"let me get back to you.\"\n"
                "Action needed: Reply manually or provide info."
            ),
            brand_name=brand.name,
        )

    async def escalate_rate_limit(self, details: str) -> None:
        """Tier 3 escalation when Gmail API is throttling."""
        await self.send(
            tier=DiscordTier.ESCALATION,
            title="Rate Limit Warning",
            description=details,
        )

    async def error_report(self, error: str, context: str) -> None:
        """Tier 3 notification for unexpected errors."""
        await self.send(
            tier=DiscordTier.ESCALATION,
            title="Error",
            description=f"{error}\nContext: {context}\nAgent is continuing with other tasks.",
        )
