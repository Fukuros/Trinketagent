"""Scheduler & Lifecycle — main event loop, orchestration, daily lifecycle management."""

from __future__ import annotations

import asyncio
import logging
import random
from datetime import datetime, timedelta
from pathlib import Path

from zoneinfo import ZoneInfo

from src.composer import Composer
from src.constants import AgentConfig, AgentMode, BrandStatus, DiscordTier
from src.database import Database
from src.discord import DiscordNotifier
from src.inbox import InboxMonitor

logger = logging.getLogger(__name__)

KILL_SWITCH_PATH = Path("data") / "KILL_SWITCH"


class FreeAgentScheduler:
    def __init__(
        self,
        config: AgentConfig,
        db: Database,
        composer: Composer,
        inbox: InboxMonitor,
        discord: DiscordNotifier,
    ):
        self._config = config
        self._db = db
        self._composer = composer
        self._inbox = inbox
        self._discord = discord
        self._tz = ZoneInfo(config.operator.timezone)
        self._shift_started_today = False
        self._shift_ended_today = False
        self._current_date: str | None = None

    async def start(self) -> None:
        """Main entry point. Runs indefinitely."""
        logger.info("FreeAgent scheduler starting (mode: %s)", self._config.mode.value)

        while True:
            if self._check_kill_switch():
                logger.info("Kill switch activated, stopping")
                await self._discord.error_report(
                    "Kill switch activated", "Agent is shutting down"
                )
                break

            if self._config.mode == AgentMode.PAUSED:
                logger.info("Agent is paused, sleeping 60s")
                await asyncio.sleep(60)
                continue

            now = datetime.now(self._tz)
            today_str = now.strftime("%Y-%m-%d")

            # Reset daily flags on new day
            if self._current_date != today_str:
                self._current_date = today_str
                self._shift_started_today = False
                self._shift_ended_today = False

            if self._is_work_hours():
                # Send shift start notification once per day
                if not self._shift_started_today:
                    await self._shift_start()
                    self._shift_started_today = True

                # Run outbound and inbox ticks
                await self._outbound_tick()
                await self._inbox_tick()
                await self._process_reply_queue()

                # Check for stale brands
                await self._check_stale_brands()

                # Sleep for a short interval before next tick
                sleep_seconds = random.randint(
                    self._config.outbound_interval_min * 60,
                    self._config.outbound_interval_max * 60,
                )
                logger.info("Sleeping %d seconds until next tick", sleep_seconds)
                await asyncio.sleep(sleep_seconds)
            else:
                # Outside work hours
                if not self._shift_ended_today and self._shift_started_today:
                    await self._shift_end()
                    self._shift_ended_today = True

                # Sleep until next work window
                next_start = now.replace(
                    hour=self._config.work_start_hour, minute=0, second=0, microsecond=0
                )
                if now.hour >= self._config.work_end_hour:
                    # Next day
                    next_start += timedelta(days=1)

                sleep_seconds = max(60, (next_start - now).total_seconds())
                logger.info(
                    "Outside work hours, sleeping until %s (%d seconds)",
                    next_start.isoformat(),
                    sleep_seconds,
                )
                await asyncio.sleep(sleep_seconds)

    async def _outbound_tick(self) -> None:
        """Single outbound cycle."""
        try:
            # Check daily send cap
            today_count = self._db.get_today_send_count()
            if today_count >= self._config.daily_send_cap:
                logger.info(
                    "Daily send cap reached (%d/%d), skipping outbound",
                    today_count,
                    self._config.daily_send_cap,
                )
                return

            # Get next queued brand
            brand = self._db.get_next_queued_brand()
            if brand is None:
                logger.info("No queued brands remaining")
                return

            logger.info("Composing email for %s (%s)", brand.name, brand.contact_email)

            # Compose the email
            composed = await self._composer.compose_initial_email(brand)

            if self._config.mode == AgentMode.DRY_RUN:
                # Post draft to Discord, don't send
                await self._discord.send(
                    tier=DiscordTier.FYI,
                    title=f"DRY RUN: Email to {brand.name}",
                    description=f"**Subject:** {composed.subject}\n\n{composed.body}",
                    brand_name=brand.name,
                    fields={"To": brand.contact_email, "Mode": "DRY RUN"},
                )
                # Still update DB to track progress in dry run
                self._db.update_brand_status(
                    brand.id, BrandStatus.CONTACTED, thread_gmail_id="dry_run"
                )
                self._db.increment_daily_stat("brands_contacted")
                logger.info("DRY RUN: Would have sent email to %s", brand.contact_email)
                return

            # LIVE mode: send via Gmail
            result = await self._inbox.gmail.send_email(
                to=brand.contact_email,
                subject=composed.subject,
                body=composed.body,
            )

            if result.success:
                self._db.mark_brand_contacted(brand.id, result.thread_id)
                self._db.record_outbound_email(
                    brand_id=brand.id,
                    gmail_message_id=result.message_id,
                    gmail_thread_id=result.thread_id,
                    subject=composed.subject,
                    body_text=composed.body,
                )
                self._db.increment_daily_stat("brands_contacted")
                logger.info("Sent email to %s (thread: %s)", brand.contact_email, result.thread_id)
            else:
                logger.error("Failed to send email to %s: %s", brand.contact_email, result.error)
                await self._discord.error_report(
                    f"Failed to send email to {brand.name}",
                    result.error or "Unknown error",
                )

        except Exception:
            logger.exception("Error in outbound tick")
            try:
                await self._discord.error_report(
                    "Outbound tick error", "See logs for details"
                )
            except Exception:
                logger.exception("Failed to send error report to Discord")

    async def _inbox_tick(self) -> None:
        """Single inbox cycle."""
        try:
            result = await self._inbox.check_and_process()
            if result.messages_processed > 0:
                logger.info(
                    "Inbox tick: processed=%d, replies_queued=%d, escalations=%d, offers=%d, archived=%d",
                    result.messages_processed,
                    result.replies_queued,
                    result.escalations,
                    result.offers_received,
                    result.archived,
                )
        except Exception:
            logger.exception("Error in inbox tick")
            try:
                await self._discord.error_report(
                    "Inbox tick error", "See logs for details"
                )
            except Exception:
                logger.exception("Failed to send error report to Discord")

    async def _process_reply_queue(self) -> None:
        """Check reply queue for items whose scheduled send time has passed."""
        try:
            pending = self._db.get_pending_replies()
            for reply in pending:
                if self._check_kill_switch():
                    break

                brand = None
                try:
                    # Look up brand for context
                    brands = self._db.get_brands_by_status(BrandStatus.IN_CONVERSATION)
                    for b in brands:
                        if b.id == reply.brand_id:
                            brand = b
                            break

                    if self._config.mode == AgentMode.DRY_RUN:
                        await self._discord.send(
                            tier=DiscordTier.FYI,
                            title=f"DRY RUN: Reply to {brand.name if brand else 'Unknown'}",
                            description=f"**Subject:** {reply.subject}\n\n{reply.reply_body}",
                            brand_name=brand.name if brand else None,
                            fields={"Mode": "DRY RUN"},
                        )
                        self._db.mark_reply_sent(reply.id)
                        self._db.increment_daily_stat("replies_sent")
                        continue

                    # LIVE mode: send via Gmail
                    result = await self._inbox.gmail.send_email(
                        to=brand.contact_email if brand else "",
                        subject=reply.subject or "",
                        body=reply.reply_body,
                        thread_id=reply.gmail_thread_id,
                    )

                    if result.success:
                        self._db.mark_reply_sent(reply.id)
                        self._db.record_outbound_email(
                            brand_id=reply.brand_id,
                            gmail_message_id=result.message_id,
                            gmail_thread_id=result.thread_id,
                            subject=reply.subject or "",
                            body_text=reply.reply_body,
                        )
                        self._db.increment_daily_stat("replies_sent")
                        logger.info(
                            "Sent queued reply for brand %d (thread: %s)",
                            reply.brand_id,
                            reply.gmail_thread_id,
                        )
                    else:
                        logger.error(
                            "Failed to send queued reply for brand %d: %s",
                            reply.brand_id,
                            result.error,
                        )
                        if "429" in (result.error or ""):
                            await self._discord.escalate_rate_limit(
                                f"Gmail API returned 429 while sending reply. "
                                f"Details: {result.error}"
                            )
                            break  # Stop processing queue on rate limit

                except Exception:
                    logger.exception(
                        "Error processing queued reply %d", reply.id
                    )
        except Exception:
            logger.exception("Error in reply queue processing")

    async def _check_stale_brands(self) -> None:
        """Check for brands that have gone stale and mark them dead."""
        try:
            stale = self._db.get_stale_brands(self._config.dead_after_days)
            for brand in stale:
                self._db.update_brand_status(brand.id, BrandStatus.DEAD)
                self._db.increment_daily_stat("brands_marked_dead")
                await self._discord.brand_went_dead(
                    brand,
                    f"No reply after {self._config.dead_after_days} days",
                )
                logger.info("Marked brand %s as dead (no reply)", brand.name)
        except Exception:
            logger.exception("Error checking stale brands")

    def _is_work_hours(self) -> bool:
        """Check if current time is within configured work hours."""
        now = datetime.now(self._tz)
        return self._config.work_start_hour <= now.hour < self._config.work_end_hour

    def _check_kill_switch(self) -> bool:
        """Check for kill signal."""
        # File-based kill switch
        if KILL_SWITCH_PATH.exists():
            return True
        # Config-based
        if self._config.mode == AgentMode.PAUSED:
            return True
        return False

    async def _shift_start(self) -> None:
        """Called once at beginning of work day."""
        try:
            status_counts = self._db.brand_count_by_status()
            pending_replies = len(self._db.get_pending_replies())

            stats = {
                "queued": status_counts.get(BrandStatus.QUEUED.value, 0),
                "pending_replies": pending_replies,
                "in_conversation": status_counts.get(
                    BrandStatus.IN_CONVERSATION.value, 0
                ),
                "daily_cap": self._config.daily_send_cap,
            }

            await self._discord.shift_start(stats)
            logger.info("Shift started: %s", stats)
        except Exception:
            logger.exception("Error sending shift start notification")

    async def _shift_end(self) -> None:
        """Called at end of work day."""
        try:
            today = datetime.now(self._tz).strftime("%Y-%m-%d")
            log = self._db.get_daily_log(today)

            if log:
                await self._discord.shift_end(log)
                logger.info("Shift ended: %s", log)
            else:
                from src.constants import DailyLog
                empty_log = DailyLog(
                    date=today,
                    brands_contacted=0,
                    replies_sent=0,
                    replies_received=0,
                    offers_received=0,
                    escalations=0,
                    brands_marked_dead=0,
                    coupon_codes=[],
                )
                await self._discord.shift_end(empty_log)
        except Exception:
            logger.exception("Error sending shift end notification")
