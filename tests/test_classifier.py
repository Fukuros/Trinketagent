"""Tests for the Classifier module."""

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.classifier import ReplyClassifier
from src.constants import (
    AgentConfig,
    AgentMode,
    Brand,
    BrandStatus,
    GmailMessage,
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
            shipping_address="123 Test St",
            interests=["testing"],
            tone_description="casual",
            timezone="America/New_York",
        ),
    )


def _make_message(**kwargs):
    defaults = {
        "message_id": "msg_001",
        "thread_id": "thread_001",
        "from_email": "human@brand.com",
        "from_name": "Brand Rep",
        "to_email": "test@example.com",
        "subject": "Re: Fan email",
        "body_text": "Thanks for reaching out!",
        "received_at": datetime.now(timezone.utc),
        "labels": [],
    }
    defaults.update(kwargs)
    return GmailMessage(**defaults)


class TestRuleBasedClassification:
    @patch("src.classifier.anthropic.Anthropic")
    def test_noreply_address(self, mock_cls, config):
        classifier = ReplyClassifier(config)
        msg = _make_message(from_email="noreply@brand.com")

        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify(msg, None)
        )
        assert result.classification == ReplyClassification.NOREPLY

    @patch("src.classifier.anthropic.Anthropic")
    def test_no_reply_address(self, mock_cls, config):
        classifier = ReplyClassifier(config)
        msg = _make_message(from_email="no-reply@brand.com")

        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify(msg, None)
        )
        assert result.classification == ReplyClassification.NOREPLY

    @patch("src.classifier.anthropic.Anthropic")
    def test_mailer_daemon(self, mock_cls, config):
        classifier = ReplyClassifier(config)
        msg = _make_message(from_email="MAILER-DAEMON@google.com")

        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify(msg, None)
        )
        assert result.classification == ReplyClassification.NOREPLY

    @patch("src.classifier.anthropic.Anthropic")
    def test_postmaster(self, mock_cls, config):
        classifier = ReplyClassifier(config)
        msg = _make_message(from_email="postmaster@gmail.com")

        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify(msg, None)
        )
        assert result.classification == ReplyClassification.NOREPLY

    @patch("src.classifier.anthropic.Anthropic")
    def test_unsubscribe_confirmation(self, mock_cls, config):
        classifier = ReplyClassifier(config)
        msg = _make_message(
            from_email="support@brand.com",
            subject="Unsubscribe Confirmation",
        )

        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify(msg, None)
        )
        assert result.classification == ReplyClassification.MARKETING

    @patch("src.classifier.anthropic.Anthropic")
    def test_empty_body_auto_response(self, mock_cls, config):
        classifier = ReplyClassifier(config)
        msg = _make_message(body_text="ok")

        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify(msg, None)
        )
        assert result.classification == ReplyClassification.AUTO_RESPONSE


class TestLLMClassification:
    @patch("src.classifier.anthropic.Anthropic")
    def test_llm_human_positive(self, mock_anthropic_cls, config):
        mock_client = MagicMock()
        mock_anthropic_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.content = [
            MagicMock(
                text=json.dumps(
                    {
                        "classification": "human_positive",
                        "confidence": 0.92,
                        "reasoning": "Genuine human response expressing gratitude",
                        "extracted_values": [],
                    }
                )
            )
        ]
        mock_client.messages.create.return_value = mock_response

        classifier = ReplyClassifier(config)
        msg = _make_message(
            body_text="Hey! That was such a nice email. We really appreciate customers like you."
        )

        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify(msg, None)
        )
        assert result.classification == ReplyClassification.HUMAN_POSITIVE
        assert result.confidence == 0.92

    @patch("src.classifier.anthropic.Anthropic")
    def test_llm_offer_with_coupon(self, mock_anthropic_cls, config):
        mock_client = MagicMock()
        mock_anthropic_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.content = [
            MagicMock(
                text=json.dumps(
                    {
                        "classification": "offer",
                        "confidence": 0.95,
                        "reasoning": "Brand offering coupon code",
                        "extracted_values": [
                            {"value_type": "coupon_code", "value": "SUPERFAN20"}
                        ],
                    }
                )
            )
        ]
        mock_client.messages.create.return_value = mock_response

        classifier = ReplyClassifier(config)
        msg = _make_message(
            body_text="Here's a special 20% off code just for you: SUPERFAN20"
        )

        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify(msg, None)
        )
        assert result.classification == ReplyClassification.OFFER
        assert len(result.extracted_values) == 1
        assert result.extracted_values[0].value == "SUPERFAN20"

    @patch("src.classifier.anthropic.Anthropic")
    def test_llm_failure_defaults_to_weird(self, mock_anthropic_cls, config):
        mock_client = MagicMock()
        mock_anthropic_cls.return_value = mock_client
        mock_client.messages.create.side_effect = Exception("API down")

        classifier = ReplyClassifier(config)
        msg = _make_message(body_text="Some response that needs LLM classification")

        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            classifier.classify(msg, None)
        )
        assert result.classification == ReplyClassification.WEIRD
        assert result.confidence == 0.0


class TestValueExtraction:
    @patch("src.classifier.anthropic.Anthropic")
    def test_extract_coupon_codes(self, mock_cls, config):
        classifier = ReplyClassifier(config)
        msg = _make_message(
            body_text="Use code: SAVE20 at checkout for 20% off!"
        )

        import asyncio
        values = asyncio.get_event_loop().run_until_complete(
            classifier.extract_values(msg)
        )
        assert any(v.value_type == "coupon_code" and v.value == "SAVE20" for v in values)

    @patch("src.classifier.anthropic.Anthropic")
    def test_extract_tracking_number(self, mock_cls, config):
        classifier = ReplyClassifier(config)
        msg = _make_message(
            body_text="Your package tracking: 1Z999AA10123456784"
        )

        import asyncio
        values = asyncio.get_event_loop().run_until_complete(
            classifier.extract_values(msg)
        )
        assert any(v.value_type == "tracking_number" for v in values)
