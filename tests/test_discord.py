"""Tests for the Discord Notifier module."""

import asyncio
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.constants import (
    AgentConfig,
    AgentMode,
    Brand,
    BrandStatus,
    DailyLog,
    DiscordTier,
    ExtractedValue,
    GmailMessage,
    OperatorProfile,
)
from src.discord import DiscordNotifier, _truncate, TIER_COLORS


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
        discord_webhook_url="https://discord.com/api/webhooks/test/test",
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
def brand():
    return Brand(
        id=1, name="Nike", category="fitness",
        contact_email="test@nike.com", website="https://nike.com",
        products_owned=["Pegasus 41"], why_i_like_them="Great shoes",
        notes="", status=BrandStatus.CONTACTED,
        contacted_at=None, last_reply_at=None, thread_gmail_id="t1",
    )


class TestTruncate:
    def test_short_text_unchanged(self):
        assert _truncate("hello", 100) == "hello"

    def test_long_text_truncated(self):
        result = _truncate("a" * 200, 50)
        assert len(result) == 50
        assert result.endswith("...")

    def test_exact_length_unchanged(self):
        text = "a" * 50
        assert _truncate(text, 50) == text


class TestDiscordNotifier:
    @patch("src.discord.aiohttp.ClientSession")
    def test_tier1_green_color(self, mock_session_cls, config):
        notifier = DiscordNotifier(config)

        mock_resp = AsyncMock()
        mock_resp.status = 200

        mock_post = AsyncMock(return_value=mock_resp)
        mock_post.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_post.__aexit__ = AsyncMock(return_value=False)

        mock_session = AsyncMock()
        mock_session.post.return_value = mock_post
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session_cls.return_value = mock_session

        result = asyncio.get_event_loop().run_until_complete(
            notifier.send(DiscordTier.FYI, "Test", "Description")
        )

        # Verify the color used in the embed
        call_args = mock_session.post.call_args
        payload = call_args.kwargs.get("json") or call_args[1].get("json")
        assert payload["embeds"][0]["color"] == TIER_COLORS[DiscordTier.FYI]

    @patch("src.discord.aiohttp.ClientSession")
    def test_tier2_yellow_color(self, mock_session_cls, config):
        notifier = DiscordNotifier(config)

        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        mock_session = AsyncMock()
        mock_session.post.return_value = mock_resp
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session_cls.return_value = mock_session

        result = asyncio.get_event_loop().run_until_complete(
            notifier.send(DiscordTier.HEADS_UP, "Test", "Description")
        )

        call_args = mock_session.post.call_args
        payload = call_args.kwargs.get("json") or call_args[1].get("json")
        assert payload["embeds"][0]["color"] == TIER_COLORS[DiscordTier.HEADS_UP]

    @patch("src.discord.aiohttp.ClientSession")
    def test_tier3_red_color(self, mock_session_cls, config):
        notifier = DiscordNotifier(config)

        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        mock_session = AsyncMock()
        mock_session.post.return_value = mock_resp
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session_cls.return_value = mock_session

        result = asyncio.get_event_loop().run_until_complete(
            notifier.send(DiscordTier.ESCALATION, "Test", "Description")
        )

        call_args = mock_session.post.call_args
        payload = call_args.kwargs.get("json") or call_args[1].get("json")
        assert payload["embeds"][0]["color"] == TIER_COLORS[DiscordTier.ESCALATION]

    def test_webhook_failure_no_exception(self, config):
        """Webhook failure should not raise an exception."""
        notifier = DiscordNotifier(config)
        notifier._webhook_url = "https://invalid.example.com/webhook"

        # This should not raise
        result = asyncio.get_event_loop().run_until_complete(
            notifier.send(DiscordTier.FYI, "Test", "Test")
        )
        assert result is False

    def test_empty_webhook_url(self, config):
        config.discord_webhook_url = ""
        notifier = DiscordNotifier(config)
        result = asyncio.get_event_loop().run_until_complete(
            notifier.send(DiscordTier.FYI, "Test", "Test")
        )
        assert result is False

    @patch("src.discord.aiohttp.ClientSession")
    def test_long_body_truncated(self, mock_session_cls, config):
        notifier = DiscordNotifier(config)

        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        mock_session = AsyncMock()
        mock_session.post.return_value = mock_resp
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session_cls.return_value = mock_session

        long_body = "x" * 5000
        asyncio.get_event_loop().run_until_complete(
            notifier.send(
                DiscordTier.FYI, "Test", "Desc",
                raw_email_body=long_body
            )
        )

        call_args = mock_session.post.call_args
        payload = call_args.kwargs.get("json") or call_args[1].get("json")
        fields = payload["embeds"][0].get("fields", [])
        for field in fields:
            assert len(field["value"]) <= 1024
