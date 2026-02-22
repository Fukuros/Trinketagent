"""Database & State Management — SQLite schema, models, and all data access."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from zoneinfo import ZoneInfo

from src.constants import (
    AgentConfig,
    Brand,
    BrandStatus,
    DailyLog,
    EmailThread,
    QueuedReply,
    ReplyClassification,
)

logger = logging.getLogger(__name__)

SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS brands (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    category TEXT,
    contact_email TEXT NOT NULL UNIQUE,
    website TEXT,
    products_owned TEXT,
    why_i_like_them TEXT,
    notes TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    contacted_at TIMESTAMP,
    last_reply_at TIMESTAMP,
    thread_gmail_id TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS email_threads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    brand_id INTEGER NOT NULL REFERENCES brands(id),
    gmail_message_id TEXT NOT NULL UNIQUE,
    gmail_thread_id TEXT NOT NULL,
    direction TEXT NOT NULL,
    subject TEXT,
    body_text TEXT,
    classification TEXT,
    classified_at TIMESTAMP,
    sent_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS reply_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    brand_id INTEGER NOT NULL REFERENCES brands(id),
    gmail_thread_id TEXT NOT NULL,
    reply_body TEXT NOT NULL,
    subject TEXT,
    scheduled_send_at TIMESTAMP NOT NULL,
    sent BOOLEAN DEFAULT FALSE,
    sent_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS daily_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL UNIQUE,
    brands_contacted INTEGER DEFAULT 0,
    replies_sent INTEGER DEFAULT 0,
    replies_received INTEGER DEFAULT 0,
    offers_received INTEGER DEFAULT 0,
    escalations INTEGER DEFAULT 0,
    brands_marked_dead INTEGER DEFAULT 0,
    coupon_codes TEXT,
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS extracted_values (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    brand_id INTEGER NOT NULL REFERENCES brands(id),
    value_type TEXT NOT NULL,
    value TEXT NOT NULL,
    extracted_from_message_id INTEGER REFERENCES email_threads(id),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_brands_status ON brands(status);
CREATE INDEX IF NOT EXISTS idx_brands_contact_email ON brands(contact_email);
CREATE INDEX IF NOT EXISTS idx_email_threads_brand_id ON email_threads(brand_id);
CREATE INDEX IF NOT EXISTS idx_email_threads_gmail_thread_id ON email_threads(gmail_thread_id);
CREATE INDEX IF NOT EXISTS idx_reply_queue_scheduled ON reply_queue(scheduled_send_at) WHERE sent = FALSE;
CREATE INDEX IF NOT EXISTS idx_daily_log_date ON daily_log(date);
"""


class Database:
    def __init__(self, config: AgentConfig, db_path: str | None = None):
        """Initialize DB connection, run migrations if needed."""
        if db_path is None:
            db_path = str(Path("data") / "freeagent.db")

        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._tz = ZoneInfo(config.operator.timezone)

        conn = self._get_conn()
        conn.executescript(SCHEMA_SQL)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.close()

    def _get_conn(self) -> sqlite3.Connection:
        """Get a new connection (thread-safe pattern: one conn per call)."""
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _today_str(self) -> str:
        """Return today's date in YYYY-MM-DD format in operator timezone."""
        return datetime.now(self._tz).strftime("%Y-%m-%d")

    def _utcnow(self) -> str:
        """Return current UTC timestamp as ISO string."""
        return datetime.now(timezone.utc).isoformat()

    # --- Brand Operations ---

    def _row_to_brand(self, row: sqlite3.Row) -> Brand:
        """Convert a database row to a Brand dataclass."""
        products = []
        if row["products_owned"]:
            try:
                products = json.loads(row["products_owned"])
            except (json.JSONDecodeError, TypeError):
                products = []

        return Brand(
            id=row["id"],
            name=row["name"],
            category=row["category"],
            contact_email=row["contact_email"],
            website=row["website"],
            products_owned=products,
            why_i_like_them=row["why_i_like_them"],
            notes=row["notes"],
            status=BrandStatus(row["status"]),
            contacted_at=row["contacted_at"],
            last_reply_at=row["last_reply_at"],
            thread_gmail_id=row["thread_gmail_id"],
        )

    def get_next_queued_brand(self) -> Brand | None:
        """Get the next brand in QUEUED status, ordered by id (FIFO)."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM brands WHERE status = ? ORDER BY id ASC LIMIT 1",
                (BrandStatus.QUEUED.value,),
            ).fetchone()
            return self._row_to_brand(row) if row else None
        finally:
            conn.close()

    def get_brand_by_email(self, email: str) -> Brand | None:
        """Look up brand by contact email."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM brands WHERE contact_email = ?", (email,)
            ).fetchone()
            return self._row_to_brand(row) if row else None
        finally:
            conn.close()

    def get_brand_by_gmail_thread(self, thread_id: str) -> Brand | None:
        """Look up brand by Gmail thread ID."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM brands WHERE thread_gmail_id = ?", (thread_id,)
            ).fetchone()
            return self._row_to_brand(row) if row else None
        finally:
            conn.close()

    def update_brand_status(
        self,
        brand_id: int,
        status: BrandStatus,
        thread_gmail_id: str | None = None,
    ) -> None:
        """Update brand status and optionally set thread ID. Updates updated_at."""
        conn = self._get_conn()
        try:
            if thread_gmail_id is not None:
                conn.execute(
                    "UPDATE brands SET status = ?, thread_gmail_id = ?, updated_at = ? WHERE id = ?",
                    (status.value, thread_gmail_id, self._utcnow(), brand_id),
                )
            else:
                conn.execute(
                    "UPDATE brands SET status = ?, updated_at = ? WHERE id = ?",
                    (status.value, self._utcnow(), brand_id),
                )
            conn.commit()
        finally:
            conn.close()

    def mark_brand_contacted(self, brand_id: int, thread_gmail_id: str) -> None:
        """Set status=CONTACTED, set contacted_at=now, set thread_gmail_id."""
        now = self._utcnow()
        conn = self._get_conn()
        try:
            conn.execute(
                "UPDATE brands SET status = ?, contacted_at = ?, thread_gmail_id = ?, updated_at = ? WHERE id = ?",
                (BrandStatus.CONTACTED.value, now, thread_gmail_id, now, brand_id),
            )
            conn.commit()
        finally:
            conn.close()

    def get_stale_brands(self, days: int) -> list[Brand]:
        """Get brands in CONTACTED or AWAITING_REPLY status where last activity was more than `days` ago."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT * FROM brands
                   WHERE status IN (?, ?)
                   AND COALESCE(last_reply_at, contacted_at, created_at) < ?""",
                (
                    BrandStatus.CONTACTED.value,
                    BrandStatus.AWAITING_REPLY.value,
                    cutoff,
                ),
            ).fetchall()
            return [self._row_to_brand(r) for r in rows]
        finally:
            conn.close()

    def get_brands_by_status(self, status: BrandStatus) -> list[Brand]:
        """Get all brands with a given status."""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT * FROM brands WHERE status = ? ORDER BY id",
                (status.value,),
            ).fetchall()
            return [self._row_to_brand(r) for r in rows]
        finally:
            conn.close()

    def brand_count_by_status(self) -> dict[str, int]:
        """Return counts of brands in each status."""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT status, COUNT(*) as cnt FROM brands GROUP BY status"
            ).fetchall()
            return {row["status"]: row["cnt"] for row in rows}
        finally:
            conn.close()

    def seed_brands(self, brands: list[dict]) -> int:
        """Bulk insert brands from CSV import. Skips duplicates on contact_email. Returns count inserted."""
        inserted = 0
        conn = self._get_conn()
        try:
            for b in brands:
                products = b.get("products_owned", "[]")
                if isinstance(products, list):
                    products = json.dumps(products)
                try:
                    conn.execute(
                        """INSERT INTO brands (name, category, contact_email, website,
                           products_owned, why_i_like_them, notes, status)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            b["name"],
                            b.get("category"),
                            b["contact_email"],
                            b.get("website"),
                            products,
                            b.get("why_i_like_them"),
                            b.get("notes"),
                            BrandStatus.QUEUED.value,
                        ),
                    )
                    inserted += 1
                except sqlite3.IntegrityError:
                    logger.info(
                        "Skipping duplicate brand: %s (%s)",
                        b["name"],
                        b["contact_email"],
                    )
            conn.commit()
        finally:
            conn.close()
        return inserted

    # --- Email Thread Operations ---

    def record_outbound_email(
        self,
        brand_id: int,
        gmail_message_id: str,
        gmail_thread_id: str,
        subject: str,
        body_text: str,
    ) -> int:
        """Record an outbound email. Returns the email_threads.id."""
        now = self._utcnow()
        conn = self._get_conn()
        try:
            cursor = conn.execute(
                """INSERT INTO email_threads
                   (brand_id, gmail_message_id, gmail_thread_id, direction, subject, body_text, sent_at)
                   VALUES (?, ?, ?, 'outbound', ?, ?, ?)""",
                (brand_id, gmail_message_id, gmail_thread_id, subject, body_text, now),
            )
            conn.commit()
            return cursor.lastrowid  # type: ignore[return-value]
        finally:
            conn.close()

    def record_inbound_email(
        self,
        brand_id: int,
        gmail_message_id: str,
        gmail_thread_id: str,
        subject: str,
        body_text: str,
        classification: ReplyClassification,
    ) -> int:
        """Record an inbound email with its classification. Returns email_threads.id."""
        now = self._utcnow()
        conn = self._get_conn()
        try:
            cursor = conn.execute(
                """INSERT INTO email_threads
                   (brand_id, gmail_message_id, gmail_thread_id, direction,
                    subject, body_text, classification, classified_at, sent_at)
                   VALUES (?, ?, ?, 'inbound', ?, ?, ?, ?, ?)""",
                (
                    brand_id,
                    gmail_message_id,
                    gmail_thread_id,
                    subject,
                    body_text,
                    classification.value,
                    now,
                    now,
                ),
            )
            # Update brand's last_reply_at
            conn.execute(
                "UPDATE brands SET last_reply_at = ?, updated_at = ? WHERE id = ?",
                (now, now, brand_id),
            )
            conn.commit()
            return cursor.lastrowid  # type: ignore[return-value]
        finally:
            conn.close()

    def get_thread_history(self, brand_id: int) -> list[EmailThread]:
        """Get all emails for a brand, ordered chronologically."""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT * FROM email_threads WHERE brand_id = ? ORDER BY created_at ASC",
                (brand_id,),
            ).fetchall()
            return [
                EmailThread(
                    id=r["id"],
                    brand_id=r["brand_id"],
                    gmail_message_id=r["gmail_message_id"],
                    gmail_thread_id=r["gmail_thread_id"],
                    direction=r["direction"],
                    subject=r["subject"],
                    body_text=r["body_text"],
                    classification=(
                        ReplyClassification(r["classification"])
                        if r["classification"]
                        else None
                    ),
                    sent_at=r["sent_at"],
                )
                for r in rows
            ]
        finally:
            conn.close()

    def is_message_processed(self, gmail_message_id: str) -> bool:
        """Check if we've already seen/processed this Gmail message ID."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT 1 FROM email_threads WHERE gmail_message_id = ? LIMIT 1",
                (gmail_message_id,),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def get_thread_depth(self, brand_id: int) -> int:
        """Count the number of messages in a brand's thread."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT COUNT(*) as cnt FROM email_threads WHERE brand_id = ?",
                (brand_id,),
            ).fetchone()
            return row["cnt"] if row else 0
        finally:
            conn.close()

    # --- Reply Queue Operations ---

    def enqueue_reply(
        self,
        brand_id: int,
        gmail_thread_id: str,
        reply_body: str,
        subject: str,
        scheduled_send_at: datetime,
    ) -> int:
        """Add a reply to the delayed send queue. Returns reply_queue.id."""
        conn = self._get_conn()
        try:
            cursor = conn.execute(
                """INSERT INTO reply_queue
                   (brand_id, gmail_thread_id, reply_body, subject, scheduled_send_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    brand_id,
                    gmail_thread_id,
                    reply_body,
                    subject,
                    scheduled_send_at.isoformat(),
                ),
            )
            conn.commit()
            return cursor.lastrowid  # type: ignore[return-value]
        finally:
            conn.close()

    def get_pending_replies(self) -> list[QueuedReply]:
        """Get all unsent replies whose scheduled_send_at has passed."""
        now = self._utcnow()
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT * FROM reply_queue WHERE sent = FALSE AND scheduled_send_at <= ?",
                (now,),
            ).fetchall()
            return [
                QueuedReply(
                    id=r["id"],
                    brand_id=r["brand_id"],
                    gmail_thread_id=r["gmail_thread_id"],
                    reply_body=r["reply_body"],
                    subject=r["subject"],
                    scheduled_send_at=datetime.fromisoformat(r["scheduled_send_at"]),
                )
                for r in rows
            ]
        finally:
            conn.close()

    def mark_reply_sent(self, reply_id: int) -> None:
        """Mark a queued reply as sent."""
        conn = self._get_conn()
        try:
            conn.execute(
                "UPDATE reply_queue SET sent = TRUE, sent_at = ? WHERE id = ?",
                (self._utcnow(), reply_id),
            )
            conn.commit()
        finally:
            conn.close()

    # --- Daily Log Operations ---

    def _ensure_daily_log(self, conn: sqlite3.Connection) -> None:
        """Create today's daily_log row if it doesn't exist."""
        today = self._today_str()
        conn.execute(
            "INSERT OR IGNORE INTO daily_log (date) VALUES (?)", (today,)
        )

    def get_today_send_count(self) -> int:
        """Count outbound emails sent today (in operator's timezone). Used for cap enforcement."""
        now = datetime.now(self._tz)
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + timedelta(days=1)
        # Convert to UTC for comparison with stored UTC timestamps
        day_start_utc = day_start.astimezone(timezone.utc).isoformat()
        day_end_utc = day_end.astimezone(timezone.utc).isoformat()

        conn = self._get_conn()
        try:
            row = conn.execute(
                """SELECT COUNT(*) as cnt FROM email_threads
                   WHERE direction = 'outbound'
                   AND sent_at >= ? AND sent_at < ?""",
                (day_start_utc, day_end_utc),
            ).fetchone()
            return row["cnt"] if row else 0
        finally:
            conn.close()

    def increment_daily_stat(self, field: str, amount: int = 1) -> None:
        """Increment a field in today's daily_log (creates row if needed)."""
        allowed_fields = {
            "brands_contacted",
            "replies_sent",
            "replies_received",
            "offers_received",
            "escalations",
            "brands_marked_dead",
        }
        if field not in allowed_fields:
            raise ValueError(f"Invalid daily_log field: {field}")

        conn = self._get_conn()
        try:
            self._ensure_daily_log(conn)
            conn.execute(
                f"UPDATE daily_log SET {field} = {field} + ? WHERE date = ?",
                (amount, self._today_str()),
            )
            conn.commit()
        finally:
            conn.close()

    def get_daily_log(self, date: str) -> DailyLog | None:
        """Get the daily log for a specific date."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM daily_log WHERE date = ?", (date,)
            ).fetchone()
            if not row:
                return None
            codes = []
            if row["coupon_codes"]:
                try:
                    codes = json.loads(row["coupon_codes"])
                except (json.JSONDecodeError, TypeError):
                    codes = []
            return DailyLog(
                date=row["date"],
                brands_contacted=row["brands_contacted"],
                replies_sent=row["replies_sent"],
                replies_received=row["replies_received"],
                offers_received=row["offers_received"],
                escalations=row["escalations"],
                brands_marked_dead=row["brands_marked_dead"],
                coupon_codes=codes,
            )
        finally:
            conn.close()

    def get_weekly_stats(self) -> dict:
        """Aggregate stats for the last 7 days."""
        end_date = self._today_str()
        start_date = (datetime.now(self._tz) - timedelta(days=7)).strftime("%Y-%m-%d")
        conn = self._get_conn()
        try:
            row = conn.execute(
                """SELECT
                   COALESCE(SUM(brands_contacted), 0) as brands_contacted,
                   COALESCE(SUM(replies_sent), 0) as replies_sent,
                   COALESCE(SUM(replies_received), 0) as replies_received,
                   COALESCE(SUM(offers_received), 0) as offers_received,
                   COALESCE(SUM(escalations), 0) as escalations,
                   COALESCE(SUM(brands_marked_dead), 0) as brands_marked_dead
                   FROM daily_log WHERE date BETWEEN ? AND ?""",
                (start_date, end_date),
            ).fetchone()
            return dict(row) if row else {}
        finally:
            conn.close()

    # --- Extracted Values ---

    def store_extracted_value(
        self,
        brand_id: int,
        value_type: str,
        value: str,
        message_id: int | None = None,
    ) -> None:
        """Store a coupon code, tracking number, or other extracted value."""
        conn = self._get_conn()
        try:
            conn.execute(
                """INSERT INTO extracted_values
                   (brand_id, value_type, value, extracted_from_message_id)
                   VALUES (?, ?, ?, ?)""",
                (brand_id, value_type, value, message_id),
            )
            # Also append coupon codes to today's daily log
            if value_type == "coupon_code":
                self._ensure_daily_log(conn)
                row = conn.execute(
                    "SELECT coupon_codes FROM daily_log WHERE date = ?",
                    (self._today_str(),),
                ).fetchone()
                existing = []
                if row and row["coupon_codes"]:
                    try:
                        existing = json.loads(row["coupon_codes"])
                    except (json.JSONDecodeError, TypeError):
                        existing = []
                existing.append(value)
                conn.execute(
                    "UPDATE daily_log SET coupon_codes = ? WHERE date = ?",
                    (json.dumps(existing), self._today_str()),
                )
            conn.commit()
        finally:
            conn.close()
