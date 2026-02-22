"""Tests for the Database module."""

import json
import tempfile
from datetime import datetime, timedelta, timezone

import pytest

from src.constants import (
    AgentConfig,
    AgentMode,
    BrandStatus,
    OperatorProfile,
    ReplyClassification,
)
from src.database import Database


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
    db_path = str(tmp_path / "test.db")
    return Database(config, db_path=db_path)


def _seed_brand(db, name="Nike", email="test@nike.com"):
    return db.seed_brands(
        [
            {
                "name": name,
                "category": "fitness",
                "contact_email": email,
                "website": "https://nike.com",
                "products_owned": json.dumps(["Pegasus 41"]),
                "why_i_like_them": "Great shoes",
                "notes": "",
            }
        ]
    )


class TestBrandOperations:
    def test_seed_brands(self, db):
        count = _seed_brand(db)
        assert count == 1

    def test_unique_constraint_prevents_duplicates(self, db):
        _seed_brand(db)
        # Second insert with same email should be skipped
        count = _seed_brand(db)
        assert count == 0

    def test_get_next_queued_brand_fifo(self, db):
        db.seed_brands(
            [
                {"name": "BrandA", "contact_email": "a@test.com", "products_owned": "[]"},
                {"name": "BrandB", "contact_email": "b@test.com", "products_owned": "[]"},
                {"name": "BrandC", "contact_email": "c@test.com", "products_owned": "[]"},
            ]
        )
        brand = db.get_next_queued_brand()
        assert brand is not None
        assert brand.name == "BrandA"

    def test_get_next_queued_brand_skips_contacted(self, db):
        db.seed_brands(
            [
                {"name": "BrandA", "contact_email": "a@test.com", "products_owned": "[]"},
                {"name": "BrandB", "contact_email": "b@test.com", "products_owned": "[]"},
            ]
        )
        # Mark first as contacted
        brand_a = db.get_next_queued_brand()
        db.mark_brand_contacted(brand_a.id, "thread_123")

        # Next queued should be BrandB
        brand = db.get_next_queued_brand()
        assert brand is not None
        assert brand.name == "BrandB"

    def test_get_brand_by_email(self, db):
        _seed_brand(db)
        brand = db.get_brand_by_email("test@nike.com")
        assert brand is not None
        assert brand.name == "Nike"

    def test_get_brand_by_email_not_found(self, db):
        assert db.get_brand_by_email("nonexistent@test.com") is None

    def test_get_brand_by_gmail_thread(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        db.mark_brand_contacted(brand.id, "thread_456")
        found = db.get_brand_by_gmail_thread("thread_456")
        assert found is not None
        assert found.name == "Nike"

    def test_mark_brand_contacted(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        db.mark_brand_contacted(brand.id, "thread_789")
        updated = db.get_brand_by_email("test@nike.com")
        assert updated.status == BrandStatus.CONTACTED
        assert updated.thread_gmail_id == "thread_789"
        assert updated.contacted_at is not None

    def test_update_brand_status(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        db.update_brand_status(brand.id, BrandStatus.DEAD)
        updated = db.get_brand_by_email("test@nike.com")
        assert updated.status == BrandStatus.DEAD

    def test_brand_count_by_status(self, db):
        db.seed_brands(
            [
                {"name": "A", "contact_email": "a@test.com", "products_owned": "[]"},
                {"name": "B", "contact_email": "b@test.com", "products_owned": "[]"},
                {"name": "C", "contact_email": "c@test.com", "products_owned": "[]"},
            ]
        )
        # Mark one as contacted
        brand = db.get_next_queued_brand()
        db.mark_brand_contacted(brand.id, "t1")

        counts = db.brand_count_by_status()
        assert counts.get("queued", 0) == 2
        assert counts.get("contacted", 0) == 1

    def test_get_brands_by_status(self, db):
        db.seed_brands(
            [
                {"name": "A", "contact_email": "a@test.com", "products_owned": "[]"},
                {"name": "B", "contact_email": "b@test.com", "products_owned": "[]"},
            ]
        )
        queued = db.get_brands_by_status(BrandStatus.QUEUED)
        assert len(queued) == 2

    def test_get_stale_brands(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        db.mark_brand_contacted(brand.id, "t1")

        # Force contacted_at to 31 days ago
        conn = db._get_conn()
        old_date = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()
        conn.execute(
            "UPDATE brands SET contacted_at = ? WHERE id = ?", (old_date, brand.id)
        )
        conn.commit()
        conn.close()

        stale = db.get_stale_brands(30)
        assert len(stale) == 1
        assert stale[0].name == "Nike"

    def test_state_machine_queued_to_contacted_to_dead(self, db):
        """Full lifecycle: queued -> contacted -> dead (bounce)."""
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        assert brand.status == BrandStatus.QUEUED

        db.mark_brand_contacted(brand.id, "t1")
        brand = db.get_brand_by_email("test@nike.com")
        assert brand.status == BrandStatus.CONTACTED

        db.update_brand_status(brand.id, BrandStatus.DEAD)
        brand = db.get_brand_by_email("test@nike.com")
        assert brand.status == BrandStatus.DEAD

    def test_state_machine_full_conversation(self, db):
        """Full lifecycle: queued -> contacted -> awaiting_reply -> in_conversation -> complete."""
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        assert brand.status == BrandStatus.QUEUED

        db.mark_brand_contacted(brand.id, "t1")
        brand = db.get_brand_by_email("test@nike.com")
        assert brand.status == BrandStatus.CONTACTED

        db.update_brand_status(brand.id, BrandStatus.AWAITING_REPLY)
        brand = db.get_brand_by_email("test@nike.com")
        assert brand.status == BrandStatus.AWAITING_REPLY

        db.update_brand_status(brand.id, BrandStatus.IN_CONVERSATION)
        brand = db.get_brand_by_email("test@nike.com")
        assert brand.status == BrandStatus.IN_CONVERSATION

        db.update_brand_status(brand.id, BrandStatus.COMPLETE)
        brand = db.get_brand_by_email("test@nike.com")
        assert brand.status == BrandStatus.COMPLETE


class TestEmailThreadOperations:
    def test_record_outbound_email(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        msg_id = db.record_outbound_email(
            brand_id=brand.id,
            gmail_message_id="msg_001",
            gmail_thread_id="thread_001",
            subject="Hey Nike!",
            body_text="Love your shoes.",
        )
        assert msg_id > 0

    def test_record_inbound_email(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        msg_id = db.record_inbound_email(
            brand_id=brand.id,
            gmail_message_id="msg_002",
            gmail_thread_id="thread_001",
            subject="Re: Hey Nike!",
            body_text="Thanks for the love!",
            classification=ReplyClassification.HUMAN_POSITIVE,
        )
        assert msg_id > 0

    def test_is_message_processed(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        assert not db.is_message_processed("msg_003")

        db.record_outbound_email(
            brand.id, "msg_003", "thread_002", "Subject", "Body"
        )
        assert db.is_message_processed("msg_003")

    def test_get_thread_history(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        db.record_outbound_email(brand.id, "msg_a", "t1", "Hi", "Hello")
        db.record_inbound_email(
            brand.id, "msg_b", "t1", "Re: Hi", "Reply",
            ReplyClassification.HUMAN_POSITIVE,
        )

        history = db.get_thread_history(brand.id)
        assert len(history) == 2
        assert history[0].direction == "outbound"
        assert history[1].direction == "inbound"

    def test_thread_depth(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        for i in range(3):
            db.record_outbound_email(brand.id, f"out_{i}", "t1", "Sub", "Body")
        assert db.get_thread_depth(brand.id) == 3


class TestReplyQueue:
    def test_enqueue_and_get_pending(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()

        # Schedule for past (should be immediately pending)
        past = datetime.now(timezone.utc) - timedelta(minutes=5)
        reply_id = db.enqueue_reply(
            brand_id=brand.id,
            gmail_thread_id="t1",
            reply_body="Thanks!",
            subject="Re: Hi",
            scheduled_send_at=past,
        )
        assert reply_id > 0

        pending = db.get_pending_replies()
        assert len(pending) == 1
        assert pending[0].reply_body == "Thanks!"

    def test_future_replies_not_pending(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()

        future = datetime.now(timezone.utc) + timedelta(hours=2)
        db.enqueue_reply(brand.id, "t1", "Later", "Re: Hi", future)

        pending = db.get_pending_replies()
        assert len(pending) == 0

    def test_mark_reply_sent(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        past = datetime.now(timezone.utc) - timedelta(minutes=5)
        reply_id = db.enqueue_reply(brand.id, "t1", "Done", "Re: Hi", past)

        db.mark_reply_sent(reply_id)
        pending = db.get_pending_replies()
        assert len(pending) == 0


class TestDailyLog:
    def test_get_today_send_count_empty(self, db):
        assert db.get_today_send_count() == 0

    def test_get_today_send_count_with_sends(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        db.record_outbound_email(brand.id, "msg_x", "t1", "Sub", "Body")
        assert db.get_today_send_count() == 1

    def test_increment_daily_stat(self, db):
        db.increment_daily_stat("brands_contacted", 3)
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        # Use internal tz for the actual date lookup
        log = db.get_daily_log(db._today_str())
        assert log is not None
        assert log.brands_contacted == 3

    def test_increment_daily_stat_invalid_field(self, db):
        with pytest.raises(ValueError):
            db.increment_daily_stat("invalid_field")

    def test_get_weekly_stats(self, db):
        db.increment_daily_stat("brands_contacted", 5)
        db.increment_daily_stat("offers_received", 2)
        stats = db.get_weekly_stats()
        assert stats["brands_contacted"] == 5
        assert stats["offers_received"] == 2


class TestExtractedValues:
    def test_store_extracted_value(self, db):
        _seed_brand(db)
        brand = db.get_next_queued_brand()
        db.store_extracted_value(brand.id, "coupon_code", "SAVE20")
        # Should be recorded in daily log coupon codes
        log = db.get_daily_log(db._today_str())
        assert log is not None
        assert "SAVE20" in log.coupon_codes
