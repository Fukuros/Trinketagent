"""Tests for the Composer module."""

import json
from unittest.mock import MagicMock, patch

import pytest

from src.composer import Composer, _parse_llm_json, _format_thread_history
from src.constants import (
    AgentConfig,
    AgentMode,
    Brand,
    BrandStatus,
    ComposedEmail,
    EmailThread,
    OperatorProfile,
    ReplyClassification,
)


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
            shipping_address="123 Test St, City, ST 12345",
            interests=["running", "tech"],
            tone_description="casual and genuine",
            timezone="America/New_York",
        ),
    )


@pytest.fixture
def brand():
    return Brand(
        id=1,
        name="Nike",
        category="fitness",
        contact_email="test@nike.com",
        website="https://nike.com",
        products_owned=["Pegasus 41", "Dri-FIT shorts"],
        why_i_like_them="Best running shoes",
        notes="Also interested in trail line",
        status=BrandStatus.QUEUED,
        contacted_at=None,
        last_reply_at=None,
        thread_gmail_id=None,
    )


class TestParseJson:
    def test_clean_json(self):
        result = _parse_llm_json('{"subject": "Hi", "body": "Hello"}')
        assert result["subject"] == "Hi"

    def test_json_with_code_fences(self):
        text = '```json\n{"subject": "Hi", "body": "Hello"}\n```'
        result = _parse_llm_json(text)
        assert result["subject"] == "Hi"

    def test_json_with_surrounding_text(self):
        text = 'Here is the email:\n{"subject": "Hi", "body": "Hello"}\nDone.'
        result = _parse_llm_json(text)
        assert result["subject"] == "Hi"

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError):
            _parse_llm_json("not json at all")


class TestFormatThreadHistory:
    def test_formats_correctly(self):
        history = [
            EmailThread(
                id=1, brand_id=1, gmail_message_id="m1", gmail_thread_id="t1",
                direction="outbound", subject="Hi Nike", body_text="Love your shoes.",
                classification=None, sent_at=None,
            ),
            EmailThread(
                id=2, brand_id=1, gmail_message_id="m2", gmail_thread_id="t1",
                direction="inbound", subject="Re: Hi Nike", body_text="Thanks!",
                classification=ReplyClassification.HUMAN_POSITIVE, sent_at=None,
            ),
        ]
        formatted = _format_thread_history(history)
        assert "YOU SENT" in formatted
        assert "THEY SENT" in formatted
        assert "Love your shoes." in formatted
        assert "Thanks!" in formatted


class TestComposer:
    @patch("src.composer.anthropic.Anthropic")
    def test_compose_initial_email(self, mock_anthropic_cls, config, brand):
        mock_client = MagicMock()
        mock_anthropic_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.content = [
            MagicMock(text='{"subject": "Fan of Pegasus 41", "body": "Hey Nike team, just wanted to reach out. The Pegasus 41 has been my go-to for every run. Thanks for making such solid gear.\\n\\nTest"}')
        ]
        mock_client.messages.create.return_value = mock_response

        composer = Composer(config)

        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            composer.compose_initial_email(brand)
        )

        assert isinstance(result, ComposedEmail)
        assert result.subject == "Fan of Pegasus 41"
        assert "Pegasus 41" in result.body
        # Ensure no shipping address in initial email
        assert "123 Test St" not in result.body

    @patch("src.composer.anthropic.Anthropic")
    def test_compose_reply_offer_includes_address(self, mock_anthropic_cls, config, brand):
        mock_client = MagicMock()
        mock_anthropic_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.content = [
            MagicMock(text='{"body": "That would be amazing! My address is 123 Test St, City, ST 12345. Thanks so much!", "needs_escalation": false, "escalation_reason": null}')
        ]
        mock_client.messages.create.return_value = mock_response

        composer = Composer(config)

        history = [
            EmailThread(
                id=1, brand_id=1, gmail_message_id="m1", gmail_thread_id="t1",
                direction="outbound", subject="Hi", body_text="Love your stuff.",
                classification=None, sent_at=None,
            ),
            EmailThread(
                id=2, brand_id=1, gmail_message_id="m2", gmail_thread_id="t1",
                direction="inbound", subject="Re: Hi",
                body_text="We'd love to send you something! What's your address?",
                classification=ReplyClassification.OFFER, sent_at=None,
            ),
        ]

        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            composer.compose_reply(brand, history, ReplyClassification.OFFER)
        )

        assert isinstance(result, ComposedEmail)
        # Verify the system prompt included the address (check the create call)
        call_kwargs = mock_client.messages.create.call_args
        system_prompt = call_kwargs.kwargs.get("system") or call_kwargs[1].get("system", "")
        assert "123 Test St" in system_prompt

    @patch("src.composer.anthropic.Anthropic")
    def test_compose_reply_non_offer_excludes_address(self, mock_anthropic_cls, config, brand):
        mock_client = MagicMock()
        mock_anthropic_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.content = [
            MagicMock(text='{"body": "Thanks!", "needs_escalation": false, "escalation_reason": null}')
        ]
        mock_client.messages.create.return_value = mock_response

        composer = Composer(config)

        history = [
            EmailThread(
                id=1, brand_id=1, gmail_message_id="m1", gmail_thread_id="t1",
                direction="inbound", subject="Hi", body_text="Nice email!",
                classification=ReplyClassification.HUMAN_POSITIVE, sent_at=None,
            ),
        ]

        import asyncio
        asyncio.get_event_loop().run_until_complete(
            composer.compose_reply(brand, history, ReplyClassification.HUMAN_POSITIVE)
        )

        call_kwargs = mock_client.messages.create.call_args
        system_prompt = call_kwargs.kwargs.get("system") or call_kwargs[1].get("system", "")
        assert "123 Test St" not in system_prompt

    @patch("src.composer.anthropic.Anthropic")
    def test_compose_reply_escalation(self, mock_anthropic_cls, config, brand):
        mock_client = MagicMock()
        mock_anthropic_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.content = [
            MagicMock(text='{"body": "Great question — let me think about that and get back to you.", "needs_escalation": true, "escalation_reason": "They asked for social media handle"}')
        ]
        mock_client.messages.create.return_value = mock_response

        composer = Composer(config)

        history = [
            EmailThread(
                id=1, brand_id=1, gmail_message_id="m1", gmail_thread_id="t1",
                direction="inbound", subject="Question",
                body_text="What's your social media handle?",
                classification=ReplyClassification.HUMAN_QUESTION, sent_at=None,
            ),
        ]

        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            composer.compose_reply(brand, history, ReplyClassification.HUMAN_QUESTION)
        )

        assert result.needs_escalation is True
        assert result.escalation_reason is not None
