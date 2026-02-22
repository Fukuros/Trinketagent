"""Tests for the Inbox Monitor module."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.constants import (
    AgentConfig,
    AgentMode,
    Brand,
    BrandStatus,
    ClassificationResult,
    ComposedEmail,
    ExtractedValue,
    GmailMessage,
    OperatorProfile,
    ReplyClassification,
    SendResult,
)
from src.database import Database
from src.inbox import InboxMonitor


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


def _make_message(**kwargs):
    defaults = {
        "message_id": "msg_001",
        "thread_id": "thread_001",
        "from_email": "test@nike.com",
        "from_name": "Nike Support",
        "to_email": "test@example.com",
        "subject": "Re: Fan email",
        "body_text": "Thanks for reaching out! We really appreciate it.",
        "received_at": datetime.now(timezone.utc),
        "labels": [],
    }
    defaults.update(kwargs)
    return GmailMessage(**defaults)


class TestInboxMonitor:
    @patch("src.inbox.GmailClient")
    @patch("src.inbox.ReplyClassifier")
    @patch("src.inbox.Composer")
    def test_unknown_sender_archived(self, mock_composer_cls, mock_classifier_cls, mock_gmail_cls, config, db):
        """Messages from unknown senders should be archived and skipped."""
        mock_gmail = MagicMock()
        mock_gmail.get_new_messages = AsyncMock(
            return_value=[_make_message(from_email="unknown@random.com")]
        )
        mock_gmail.archive_message = AsyncMock()

        inbox = InboxMonitor(config, db)
        inbox.gmail = mock_gmail

        result = asyncio.get_event_loop().run_until_complete(
            inbox.check_and_process()
        )

        assert result.archived == 1
        mock_gmail.archive_message.assert_called_once()

    @patch("src.inbox.GmailClient")
    @patch("src.inbox.ReplyClassifier")
    @patch("src.inbox.Composer")
    def test_duplicate_message_skipped(self, mock_composer_cls, mock_classifier_cls, mock_gmail_cls, config, db):
        """Already-processed messages should be skipped."""
        # Seed a brand and record a message
        db.seed_brands([{
            "name": "Nike", "contact_email": "test@nike.com", "products_owned": "[]"
        }])
        brand = db.get_next_queued_brand()
        db.mark_brand_contacted(brand.id, "thread_001")
        db.record_outbound_email(brand.id, "msg_001", "thread_001", "Hi", "Hello")

        mock_gmail = MagicMock()
        mock_gmail.get_new_messages = AsyncMock(
            return_value=[_make_message(message_id="msg_001")]
        )

        inbox = InboxMonitor(config, db)
        inbox.gmail = mock_gmail

        result = asyncio.get_event_loop().run_until_complete(
            inbox.check_and_process()
        )

        # Should not process the duplicate
        assert result.messages_processed == 0

    @patch("src.inbox.GmailClient")
    @patch("src.inbox.ReplyClassifier")
    @patch("src.inbox.Composer")
    def test_bounce_marks_brand_dead(self, mock_composer_cls, mock_classifier_cls, mock_gmail_cls, config, db):
        """Bounce messages should mark brand as DEAD."""
        db.seed_brands([{
            "name": "Nike", "contact_email": "test@nike.com", "products_owned": "[]"
        }])
        brand = db.get_next_queued_brand()
        db.mark_brand_contacted(brand.id, "thread_001")

        mock_gmail = MagicMock()
        mock_gmail.get_new_messages = AsyncMock(
            return_value=[
                _make_message(
                    message_id="bounce_001",
                    from_email="MAILER-DAEMON@google.com",
                    thread_id="thread_001",
                    body_text="Delivery failed",
                )
            ]
        )
        mock_gmail.archive_message = AsyncMock()

        inbox = InboxMonitor(config, db)
        inbox.gmail = mock_gmail

        asyncio.get_event_loop().run_until_complete(inbox.check_and_process())

        updated = db.get_brand_by_email("test@nike.com")
        assert updated.status == BrandStatus.DEAD

    @patch("src.inbox.GmailClient")
    @patch("src.inbox.ReplyClassifier")
    @patch("src.inbox.Composer")
    def test_weird_message_no_reply_escalation(self, mock_composer_cls, mock_classifier_cls, mock_gmail_cls, config, db):
        """WEIRD messages should trigger escalation with no auto-reply."""
        db.seed_brands([{
            "name": "Nike", "contact_email": "test@nike.com", "products_owned": "[]"
        }])
        brand = db.get_next_queued_brand()
        db.mark_brand_contacted(brand.id, "thread_001")

        mock_gmail = MagicMock()
        mock_gmail.get_new_messages = AsyncMock(
            return_value=[_make_message(message_id="weird_001", body_text="Are you a bot?")]
        )
        mock_gmail.archive_message = AsyncMock()

        mock_classifier = MagicMock()
        mock_classifier.classify = AsyncMock(
            return_value=ClassificationResult(
                classification=ReplyClassification.WEIRD,
                confidence=0.45,
                reasoning="Suspicious tone",
                extracted_values=[],
            )
        )

        mock_discord = MagicMock()
        mock_discord.escalate_weird = AsyncMock()

        inbox = InboxMonitor(config, db)
        inbox.gmail = mock_gmail
        inbox.classifier = mock_classifier
        inbox.set_discord(mock_discord)

        result = asyncio.get_event_loop().run_until_complete(
            inbox.check_and_process()
        )

        assert result.escalations == 1
        mock_discord.escalate_weird.assert_called_once()
        # Composer should NOT have been called
        mock_composer_cls.return_value.compose_reply.assert_not_called()

    @patch("src.inbox.GmailClient")
    @patch("src.inbox.ReplyClassifier")
    @patch("src.inbox.Composer")
    def test_legal_message_no_reply_escalation(self, mock_composer_cls, mock_classifier_cls, mock_gmail_cls, config, db):
        """LEGAL_OR_SENSITIVE messages should trigger escalation with no auto-reply."""
        db.seed_brands([{
            "name": "Nike", "contact_email": "test@nike.com", "products_owned": "[]"
        }])
        brand = db.get_next_queued_brand()
        db.mark_brand_contacted(brand.id, "thread_001")

        mock_gmail = MagicMock()
        mock_gmail.get_new_messages = AsyncMock(
            return_value=[
                _make_message(
                    message_id="legal_001",
                    body_text="Please sign this NDA before we proceed.",
                )
            ]
        )

        mock_classifier = MagicMock()
        mock_classifier.classify = AsyncMock(
            return_value=ClassificationResult(
                classification=ReplyClassification.LEGAL_OR_SENSITIVE,
                confidence=0.9,
                reasoning="Contains NDA request",
                extracted_values=[],
            )
        )

        mock_discord = MagicMock()
        mock_discord.escalate_legal = AsyncMock()

        inbox = InboxMonitor(config, db)
        inbox.gmail = mock_gmail
        inbox.classifier = mock_classifier
        inbox.set_discord(mock_discord)

        result = asyncio.get_event_loop().run_until_complete(
            inbox.check_and_process()
        )

        assert result.escalations == 1
        mock_discord.escalate_legal.assert_called_once()

    @patch("src.inbox.GmailClient")
    @patch("src.inbox.ReplyClassifier")
    @patch("src.inbox.Composer")
    def test_offer_queues_reply_and_notifies(self, mock_composer_cls, mock_classifier_cls, mock_gmail_cls, config, db):
        """OFFER messages should queue a reply and send Discord notification."""
        db.seed_brands([{
            "name": "Nike", "contact_email": "test@nike.com",
            "products_owned": json.dumps(["Pegasus"]),
            "why_i_like_them": "Great shoes",
        }])
        brand = db.get_next_queued_brand()
        db.mark_brand_contacted(brand.id, "thread_001")

        mock_gmail = MagicMock()
        mock_gmail.get_new_messages = AsyncMock(
            return_value=[
                _make_message(
                    message_id="offer_001",
                    body_text="We'd love to send you a care package! What's your address?",
                )
            ]
        )

        mock_classifier = MagicMock()
        mock_classifier.classify = AsyncMock(
            return_value=ClassificationResult(
                classification=ReplyClassification.OFFER,
                confidence=0.95,
                reasoning="Offering to send product",
                extracted_values=[],
            )
        )

        mock_composer = MagicMock()
        mock_composer.compose_reply = AsyncMock(
            return_value=ComposedEmail(
                subject="", body="Thanks! My address is 123 Test St."
            )
        )

        mock_discord = MagicMock()
        mock_discord.offer_received = AsyncMock()

        inbox = InboxMonitor(config, db)
        inbox.gmail = mock_gmail
        inbox.classifier = mock_classifier
        inbox.composer = mock_composer
        inbox.set_discord(mock_discord)

        result = asyncio.get_event_loop().run_until_complete(
            inbox.check_and_process()
        )

        assert result.offers_received == 1
        assert result.replies_queued == 1
        mock_discord.offer_received.assert_called_once()

    @patch("src.inbox.GmailClient")
    @patch("src.inbox.ReplyClassifier")
    @patch("src.inbox.Composer")
    def test_thread_depth_limit(self, mock_composer_cls, mock_classifier_cls, mock_gmail_cls, config, db):
        """Thread depth limit should prevent further replies."""
        db.seed_brands([{
            "name": "Nike", "contact_email": "test@nike.com", "products_owned": "[]"
        }])
        brand = db.get_next_queued_brand()
        db.mark_brand_contacted(brand.id, "thread_001")

        # Add messages to reach max depth (5)
        for i in range(5):
            direction = "outbound" if i % 2 == 0 else "inbound"
            if direction == "outbound":
                db.record_outbound_email(brand.id, f"msg_{i}", "thread_001", "Sub", "Body")
            else:
                db.record_inbound_email(
                    brand.id, f"msg_{i}", "thread_001", "Sub", "Body",
                    ReplyClassification.HUMAN_POSITIVE,
                )

        mock_gmail = MagicMock()
        mock_gmail.get_new_messages = AsyncMock(
            return_value=[
                _make_message(
                    message_id="msg_over_limit",
                    body_text="Another reply that exceeds depth",
                )
            ]
        )

        mock_classifier = MagicMock()
        mock_classifier.classify = AsyncMock(
            return_value=ClassificationResult(
                classification=ReplyClassification.HUMAN_POSITIVE,
                confidence=0.9,
                reasoning="Positive",
                extracted_values=[],
            )
        )

        inbox = InboxMonitor(config, db)
        inbox.gmail = mock_gmail
        inbox.classifier = mock_classifier

        asyncio.get_event_loop().run_until_complete(inbox.check_and_process())

        updated = db.get_brand_by_email("test@nike.com")
        assert updated.status == BrandStatus.COMPLETE
