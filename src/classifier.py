"""Reply Classifier — rule-based + LLM classification of inbound emails."""

from __future__ import annotations

import json
import logging
import re

import anthropic

from src.constants import (
    AgentConfig,
    Brand,
    ClassificationResult,
    ExtractedValue,
    GmailMessage,
    ReplyClassification,
)

logger = logging.getLogger(__name__)

CLASSIFIER_SYSTEM_PROMPT = """\
You are classifying an inbound email received in response to a fan appreciation
message sent to a brand. Classify it into exactly one category.

CATEGORIES:
- auto_response: Automated "thanks for contacting us" or ticket confirmation.
  Indicators: ticket numbers, "we'll get back to you", no human name, boilerplate.
- noreply: From a no-reply address (should have been caught by rules, but backup).
- human_positive: A real human engaging positively. They appreciated the message,
  are continuing conversation, or expressing thanks.
- human_question: A real human asked a specific question that needs answering.
- offer: They are offering to send something — free product, samples, coupon,
  PR package. OR they're asking for a shipping address. This is the high-value category.
- marketing: Newsletter signup confirmation, promotional blast, general marketing.
- weird: Doesn't fit other categories. Tone is aggressive, confusing, or off.
  Anything you're less than 70% confident about.
- legal_or_sensitive: Mentions contracts, NDAs, terms of service, influencer
  agreements, legal language, or asks for tax information (W-9, 1099).

ALSO EXTRACT: If the message contains any coupon codes, discount links, tracking
numbers, or promo codes, extract them.

EMAIL FROM: {from_email} ({from_name})
SUBJECT: {subject}
BODY:
{body}

Return JSON:
{{
  "classification": "one_of_the_categories",
  "confidence": 0.0,
  "reasoning": "brief explanation",
  "extracted_values": [
    {{"value_type": "coupon_code", "value": "SAVE20"}}
  ]
}}
"""


def _parse_json_response(text: str) -> dict:
    """Parse JSON from LLM response, handling code fences."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        raise ValueError(f"Could not parse classifier JSON: {text[:200]}")


class ReplyClassifier:
    def __init__(self, config: AgentConfig):
        """Initialize Anthropic client for classification."""
        self._client = anthropic.Anthropic()
        self._model = config.anthropic_model

    def _rule_based_classify(self, message: GmailMessage) -> ReplyClassification | None:
        """First pass: rule-based checks (fast, no LLM call). Returns None if LLM needed."""
        from_lower = message.from_email.lower()

        # Noreply addresses
        if any(
            pattern in from_lower
            for pattern in ["noreply", "no-reply", "mailer-daemon", "postmaster"]
        ):
            return ReplyClassification.NOREPLY

        # Bounce detection
        if "mailer-daemon" in from_lower or "postmaster" in from_lower:
            return ReplyClassification.NOREPLY

        subject_lower = (message.subject or "").lower()
        if "unsubscribe" in subject_lower and "confirm" in subject_lower:
            return ReplyClassification.MARKETING

        # Empty or near-empty body
        body = (message.body_text or "").strip()
        if len(body) < 10:
            return ReplyClassification.AUTO_RESPONSE

        return None

    async def classify(
        self, message: GmailMessage, brand: Brand | None
    ) -> ClassificationResult:
        """Classify an inbound email using rules first, then LLM."""
        # First pass: rule-based
        rule_result = self._rule_based_classify(message)
        if rule_result is not None:
            return ClassificationResult(
                classification=rule_result,
                confidence=0.95,
                reasoning=f"Rule-based: matched pattern for {rule_result.value}",
                extracted_values=[],
            )

        # Second pass: LLM classification
        prompt = CLASSIFIER_SYSTEM_PROMPT.format(
            from_email=message.from_email,
            from_name=message.from_name or "Unknown",
            subject=message.subject,
            body=message.body_text,
        )

        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=512,
                temperature=0.0,
                system=prompt,
                messages=[
                    {"role": "user", "content": "Classify this email now."}
                ],
            )

            text = response.content[0].text
            parsed = _parse_json_response(text)

            classification = ReplyClassification(parsed["classification"])
            extracted = [
                ExtractedValue(
                    value_type=v["value_type"],
                    value=v["value"],
                )
                for v in parsed.get("extracted_values", [])
            ]

            return ClassificationResult(
                classification=classification,
                confidence=float(parsed.get("confidence", 0.5)),
                reasoning=parsed.get("reasoning", ""),
                extracted_values=extracted,
            )
        except Exception:
            logger.exception("LLM classification failed, defaulting to WEIRD")
            return ClassificationResult(
                classification=ReplyClassification.WEIRD,
                confidence=0.0,
                reasoning="LLM classification failed — escalating for safety",
                extracted_values=[],
            )

    async def extract_values(self, message: GmailMessage) -> list[ExtractedValue]:
        """Secondary extraction pass — looks for coupon codes, tracking numbers, etc."""
        values = []
        body = message.body_text or ""

        # Simple regex-based extraction for common patterns
        # Coupon codes: ALL_CAPS or alphanumeric with common prefixes
        coupon_patterns = re.findall(
            r"(?:code|coupon|promo|discount)[:\s]+([A-Z0-9]{4,20})",
            body,
            re.IGNORECASE,
        )
        for code in coupon_patterns:
            values.append(ExtractedValue(value_type="coupon_code", value=code.upper()))

        # Tracking numbers (common carriers)
        tracking_patterns = re.findall(
            r"(?:tracking|track)[:\s#]+([A-Z0-9]{10,30})",
            body,
            re.IGNORECASE,
        )
        for num in tracking_patterns:
            values.append(ExtractedValue(value_type="tracking_number", value=num))

        # Discount links
        link_patterns = re.findall(
            r"(https?://\S*(?:discount|coupon|promo|offer)\S*)",
            body,
            re.IGNORECASE,
        )
        for link in link_patterns:
            values.append(ExtractedValue(value_type="discount_link", value=link))

        return values
