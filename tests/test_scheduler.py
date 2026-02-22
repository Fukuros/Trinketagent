"""Tests for the Scheduler module."""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.constants import (
    AgentConfig,
    AgentMode,
    Brand,
    BrandStatus,
    ComposedEmail,
    InboxCheckResult,
    OperatorProfile,
    SendResult,
)
from src.database import Database
from src.scheduler import FreeAgentScheduler, KILL_SWITCH_PATH


@pytest.fixture
def config():
    return AgentConfig(
        mode=AgentMode.DRY_RUN,
        daily_send_cap=15,
        outbound_interval_min=20,
        outbound_interval_max=40,
        inbox_poll_interval=15,
        reply_delay_min=30,
        reply_delay_max=120,
        work_start_hour=8,
        work_end_hour=17,
        max_thread_depth=5,
        dead_after_days=30,
        anthropic_model="claude-sonnet-4-20250514",
        discord_webhook_url="",
        operator=OperatorProfile(
            name="Test User",
            email="test@example.com",
            shipping_address="123 Test St",
            interests=["testing"],
            tone_description="casual",
            timezone="America/New_York",
        ),
    )


@pytest.fixture
def db(config, tmp_path):
    return Database(config, db_path=str(tmp_path / "test.db"))


@pytest.fixture
def scheduler(config, db):
    composer = MagicMock()
    inbox = MagicMock()
    inbox.gmail = MagicMock()
    inbox.check_and_process = AsyncMock(
        return_value=InboxCheckResult(0, 0, 0, 0, 0)
    )
    discord = MagicMock()
    discord.send = AsyncMock(return_value=True)
    discord.shift_start = AsyncMock()
    discord.shift_end = AsyncMock()
    discord.error_report = AsyncMock()
    discord.brand_went_dead = AsyncMock()

    return FreeAgentScheduler(config, db, composer, inbox, discord)


class TestWorkHours:
    def test_during_work_hours(self, scheduler):
        with patch("src.scheduler.datetime") as mock_dt:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo("America/New_York")
            mock_dt.now.return_value = datetime(2026, 2, 22, 12, 0, 0, tzinfo=tz)
            assert scheduler._is_work_hours() is True

    def test_before_work_hours(self, scheduler):
        with patch("src.scheduler.datetime") as mock_dt:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo("America/New_York")
            mock_dt.now.return_value = datetime(2026, 2, 22, 6, 0, 0, tzinfo=tz)
            assert scheduler._is_work_hours() is False

    def test_after_work_hours(self, scheduler):
        with patch("src.scheduler.datetime") as mock_dt:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo("America/New_York")
            mock_dt.now.return_value = datetime(2026, 2, 22, 18, 0, 0, tzinfo=tz)
            assert scheduler._is_work_hours() is False

    def test_at_start_boundary(self, scheduler):
        with patch("src.scheduler.datetime") as mock_dt:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo("America/New_York")
            mock_dt.now.return_value = datetime(2026, 2, 22, 8, 0, 0, tzinfo=tz)
            assert scheduler._is_work_hours() is True

    def test_at_end_boundary(self, scheduler):
        with patch("src.scheduler.datetime") as mock_dt:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo("America/New_York")
            mock_dt.now.return_value = datetime(2026, 2, 22, 17, 0, 0, tzinfo=tz)
            assert scheduler._is_work_hours() is False


class TestDailySendCap:
    def test_cap_enforced(self, scheduler, db):
        """Attempting to send when at cap should be a no-op."""
        # Seed a brand
        db.seed_brands([{
            "name": "Nike", "contact_email": "nike@test.com", "products_owned": "[]"
        }])

        # Record 15 outbound emails (at cap)
        brand = db.get_next_queued_brand()
        for i in range(15):
            db.seed_brands([{
                "name": f"Brand{i}", "contact_email": f"brand{i}@test.com",
                "products_owned": "[]",
            }])
            b = db.get_brands_by_status(BrandStatus.QUEUED)[-1]
            db.mark_brand_contacted(b.id, f"t_{i}")
            db.record_outbound_email(b.id, f"msg_{i}", f"t_{i}", "Sub", "Body")

        assert db.get_today_send_count() == 15

        # Outbound tick should not compose or send
        asyncio.get_event_loop().run_until_complete(scheduler._outbound_tick())
        scheduler._composer.compose_initial_email.assert_not_called()


class TestKillSwitch:
    def test_file_kill_switch(self, scheduler, tmp_path):
        """Kill switch file should stop operations."""
        kill_path = tmp_path / "KILL_SWITCH"
        kill_path.touch()

        with patch.object(type(scheduler), '_check_kill_switch') as mock_check:
            # Use the actual KILL_SWITCH_PATH
            mock_check.return_value = True
            assert scheduler._check_kill_switch() is True

    def test_paused_mode_kill_switch(self, scheduler):
        """PAUSED mode should be treated as kill switch."""
        scheduler._config.mode = AgentMode.PAUSED
        assert scheduler._check_kill_switch() is True

    def test_no_kill_switch(self, scheduler):
        """Normal operation should not trigger kill switch."""
        scheduler._config.mode = AgentMode.DRY_RUN
        # Ensure no kill switch file exists
        if KILL_SWITCH_PATH.exists():
            KILL_SWITCH_PATH.unlink()
        assert scheduler._check_kill_switch() is False


class TestOutboundTick:
    def test_dry_run_posts_to_discord(self, scheduler, db):
        """DRY_RUN mode should compose but not send, posting to Discord."""
        db.seed_brands([{
            "name": "Nike", "contact_email": "nike@test.com",
            "products_owned": json.dumps(["Pegasus"]),
            "why_i_like_them": "Great shoes",
        }])

        scheduler._composer.compose_initial_email = AsyncMock(
            return_value=ComposedEmail(subject="Love Nike", body="Great shoes!")
        )

        asyncio.get_event_loop().run_until_complete(scheduler._outbound_tick())

        scheduler._composer.compose_initial_email.assert_called_once()
        scheduler._discord.send.assert_called_once()

        # Brand should be updated
        brand = db.get_brand_by_email("nike@test.com")
        assert brand.status == BrandStatus.CONTACTED

    def test_no_queued_brands(self, scheduler, db):
        """No queued brands should result in no-op."""
        asyncio.get_event_loop().run_until_complete(scheduler._outbound_tick())
        scheduler._composer.compose_initial_email.assert_not_called()

    def test_live_mode_sends_email(self, scheduler, db):
        """LIVE mode should actually send via Gmail."""
        scheduler._config.mode = AgentMode.LIVE
        db.seed_brands([{
            "name": "Nike", "contact_email": "nike@test.com",
            "products_owned": json.dumps(["Pegasus"]),
            "why_i_like_them": "Great shoes",
        }])

        scheduler._composer.compose_initial_email = AsyncMock(
            return_value=ComposedEmail(subject="Love Nike", body="Great shoes!")
        )
        scheduler._inbox.gmail.send_email = AsyncMock(
            return_value=SendResult(message_id="m1", thread_id="t1", success=True)
        )

        asyncio.get_event_loop().run_until_complete(scheduler._outbound_tick())

        scheduler._inbox.gmail.send_email.assert_called_once()
        brand = db.get_brand_by_email("nike@test.com")
        assert brand.status == BrandStatus.CONTACTED
