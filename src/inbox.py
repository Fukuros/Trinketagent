"""Inbox Monitor & Reply Handler — polls Gmail, classifies, routes, and manages conversations."""

from __future__ import annotations

import logging
import random
from datetime import datetime, timedelta, timezone

from src.classifier import ReplyClassifier
from src.composer import Composer
from src.constants import (
    AgentConfig,
    Brand,
    BrandStatus,
    ClassificationResult,
    GmailMessage,
    InboxCheckResult,
    ReplyClassification,
)
from src.database import Database
from src.discord import DiscordNotifier
from src.gmail_client import GmailClient

logger = logging.getLogger(__name__)


class InboxMonitor:
    def __init__(self, config: AgentConfig, db: Database):
        self._config = config
        self._db = db
        self.gmail = GmailClient(config)
        self.classifier = ReplyClassifier(config)
        self.composer = Composer(config)
        self._discord: DiscordNotifier | None = None

    def set_discord(self, discord: DiscordNotifier) -> None:
        """Set Discord notifier (avoids circular dependency in init)."""
        self._discord = discord

    async def check_and_process(self) -> InboxCheckResult:
        """Full inbox check cycle."""
        result = InboxCheckResult(
            messages_processed=0,
            replies_queued=0,
            escalations=0,
            offers_received=0,
            archived=0,
        )

        try:
            messages = await self.gmail.get_new_messages()
        except Exception:
            logger.exception("Failed to fetch new messages")
            return result

        for message in messages:
            try:
                await self._process_message(message, result)
            except Exception:
                logger.exception(
                    "Failed to process message %s", message.message_id
                )

        return result

    async def _process_message(
        self, message: GmailMessage, result: InboxCheckResult
    ) -> None:
        """Process a single inbound message."""
        # Skip if already processed
        if self._db.is_message_processed(message.message_id):
            return

        result.messages_processed += 1

        # Try to match to a brand by thread ID first, then by sender email
        brand = self._db.get_brand_by_gmail_thread(message.thread_id)
        if brand is None:
            brand = self._db.get_brand_by_email(message.from_email)

        if brand is None:
            # Not a brand reply — archive and skip
            logger.info(
                "No brand match for message from %s, archiving",
                message.from_email,
            )
            await self.gmail.archive_message(message.message_id)
            result.archived += 1
            return

        # Detect bounces
        from_lower = message.from_email.lower()
        if "mailer-daemon" in from_lower or "postmaster" in from_lower:
            logger.info("Bounce detected for brand %s, marking dead", brand.name)
            self._db.update_brand_status(brand.id, BrandStatus.DEAD)
            self._db.increment_daily_stat("brands_marked_dead")
            self._db.record_inbound_email(
                brand_id=brand.id,
                gmail_message_id=message.message_id,
                gmail_thread_id=message.thread_id,
                subject=message.subject,
                body_text=message.body_text,
                classification=ReplyClassification.NOREPLY,
            )
            if self._discord:
                await self._discord.brand_went_dead(brand, "Email bounced")
            return

        # Classify the message
        classification_result = await self.classifier.classify(message, brand)

        # Record in DB
        msg_id = self._db.record_inbound_email(
            brand_id=brand.id,
            gmail_message_id=message.message_id,
            gmail_thread_id=message.thread_id,
            subject=message.subject,
            body_text=message.body_text,
            classification=classification_result.classification,
        )
        self._db.increment_daily_stat("replies_received")

        # Store any extracted values
        for ev in classification_result.extracted_values:
            self._db.store_extracted_value(
                brand_id=brand.id,
                value_type=ev.value_type,
                value=ev.value,
                message_id=msg_id,
            )

        # Route based on classification
        await self._route_message(message, brand, classification_result, result)

    async def _route_message(
        self,
        message: GmailMessage,
        brand: Brand,
        cr: ClassificationResult,
        result: InboxCheckResult,
    ) -> None:
        """Route based on classification."""
        classification = cr.classification

        if classification == ReplyClassification.AUTO_RESPONSE:
            await self.gmail.archive_message(message.message_id)
            self._db.update_brand_status(brand.id, BrandStatus.AWAITING_REPLY)
            result.archived += 1

        elif classification == ReplyClassification.NOREPLY:
            await self.gmail.archive_message(message.message_id)
            result.archived += 1

        elif classification == ReplyClassification.MARKETING:
            await self.gmail.archive_message(message.message_id)
            result.archived += 1
            # Notify if coupon codes found
            coupon_codes = [
                v.value
                for v in cr.extracted_values
                if v.value_type == "coupon_code"
            ]
            if coupon_codes and self._discord:
                await self._discord.coupon_received(brand, coupon_codes)

        elif classification in (
            ReplyClassification.HUMAN_POSITIVE,
            ReplyClassification.HUMAN_QUESTION,
        ):
            # Check thread depth
            if not await self._check_thread_depth(brand):
                return

            # Compose reply
            thread_history = self._db.get_thread_history(brand.id)
            composed = await self.composer.compose_reply(
                brand, thread_history, classification
            )

            # Enqueue with random delay
            delay_minutes = random.randint(
                self._config.reply_delay_min, self._config.reply_delay_max
            )
            send_at = datetime.now(timezone.utc) + timedelta(minutes=delay_minutes)
            self._db.enqueue_reply(
                brand_id=brand.id,
                gmail_thread_id=message.thread_id,
                reply_body=composed.body,
                subject=message.subject,
                scheduled_send_at=send_at,
            )
            self._db.update_brand_status(brand.id, BrandStatus.IN_CONVERSATION)
            result.replies_queued += 1

            # Handle escalation for unanswerable questions
            if composed.needs_escalation and self._discord:
                await self._discord.escalate_question(
                    brand, composed.escalation_reason or message.body_text[:200]
                )
                self._db.increment_daily_stat("escalations")
                result.escalations += 1

        elif classification == ReplyClassification.OFFER:
            # Check thread depth
            if not await self._check_thread_depth(brand):
                return

            # Compose reply with shipping address
            thread_history = self._db.get_thread_history(brand.id)
            composed = await self.composer.compose_reply(
                brand, thread_history, classification
            )

            delay_minutes = random.randint(
                self._config.reply_delay_min, self._config.reply_delay_max
            )
            send_at = datetime.now(timezone.utc) + timedelta(minutes=delay_minutes)
            self._db.enqueue_reply(
                brand_id=brand.id,
                gmail_thread_id=message.thread_id,
                reply_body=composed.body,
                subject=message.subject,
                scheduled_send_at=send_at,
            )
            self._db.update_brand_status(brand.id, BrandStatus.IN_CONVERSATION)
            self._db.increment_daily_stat("offers_received")
            result.replies_queued += 1
            result.offers_received += 1

            # Send Tier 2 Discord notification
            if self._discord:
                await self._discord.offer_received(
                    brand, message.body_text[:300], cr.extracted_values
                )

        elif classification == ReplyClassification.WEIRD:
            # Do NOT reply. Escalate only.
            if self._discord:
                await self._discord.escalate_weird(brand, message)
            self._db.increment_daily_stat("escalations")
            result.escalations += 1

        elif classification == ReplyClassification.LEGAL_OR_SENSITIVE:
            # Do NOT reply. Escalate only.
            if self._discord:
                await self._discord.escalate_legal(brand, message)
            self._db.increment_daily_stat("escalations")
            result.escalations += 1

    async def _check_thread_depth(self, brand: Brand) -> bool:
        """Check if conversation has exceeded max_thread_depth. Returns True if within limit."""
        depth = self._db.get_thread_depth(brand.id)
        if depth >= self._config.max_thread_depth:
            logger.info(
                "Thread depth limit reached for %s (%d/%d), marking complete",
                brand.name,
                depth,
                self._config.max_thread_depth,
            )
            self._db.update_brand_status(brand.id, BrandStatus.COMPLETE)
            return False
        return True
