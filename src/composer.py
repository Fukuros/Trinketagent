"""Composer — LLM-powered outbound email composition using Anthropic API."""

from __future__ import annotations

import json
import logging
import re

import anthropic

from src.constants import (
    AgentConfig,
    Brand,
    ComposedEmail,
    EmailThread,
    ReplyClassification,
)

logger = logging.getLogger(__name__)

INITIAL_EMAIL_SYSTEM_PROMPT = """\
You are composing a genuine fan appreciation email on behalf of {name}.
This is NOT a sales email, PR pitch, or influencer request. This is a real person
who uses and enjoys this brand's products writing to express appreciation.

ABOUT THE PERSON WRITING:
- Name: {name}
- Genuine interests: {interests}
- Tone: {tone}

ABOUT THE BRAND:
- Brand name: {brand_name}
- Category: {brand_category}
- Products they actually own/use: {products_owned}
- Why they like this brand: {why_i_like_them}
- Additional notes: {notes}

RULES:
1. Write 3-6 sentences. Vary length naturally.
2. Reference at least one specific product they own.
3. Include a personal detail about HOW they use the product.
4. Do NOT ask for free products, samples, or coupons.
5. Do NOT mention being an influencer, blogger, or content creator.
6. Do NOT offer to promote, review, or advertise.
7. Do NOT use corporate buzzwords or marketing language.
8. Do NOT start with "I hope this email finds you well."
9. Sound like a person talking to another person.
10. Sign off with just their first name.

Generate a subject line and email body. Return as JSON:
{{"subject": "...", "body": "..."}}
"""

REPLY_SYSTEM_PROMPT = """\
You are composing a reply in an ongoing email conversation on behalf of {name}.

CONVERSATION HISTORY:
{thread_history}

LATEST INBOUND MESSAGE CLASSIFICATION: {classification}

ABOUT THE PERSON:
- Name: {name}
- Interests: {interests}
- Tone: {tone}

BRAND CONTEXT:
- Brand: {brand_name}
- Products owned: {products_owned}
- Why they like them: {why_i_like_them}

RULES:
1. Reply naturally to whatever they said.
2. If they asked a question, answer it honestly from the context provided.
3. If they asked something you genuinely can't answer, say "Great question — \
let me think about that and get back to you" and set needs_escalation to true.
4. If classification is OFFER and they're asking for a shipping address, include:
   {shipping_address}
5. Keep the same conversational tone as the rest of the thread.
6. Do NOT over-thank or sound desperate.
7. 2-4 sentences for most replies. Match the energy of their message.

Return as JSON:
{{"body": "...", "needs_escalation": false, "escalation_reason": null}}
"""


def _parse_llm_json(text: str) -> dict:
    """Parse JSON from LLM response, handling code fences and whitespace."""
    cleaned = text.strip()
    # Strip markdown code fences
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to find JSON object in the text
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        raise ValueError(f"Could not parse JSON from LLM response: {text[:200]}")


def _format_thread_history(history: list[EmailThread]) -> str:
    """Format thread history for the LLM prompt."""
    parts = []
    for msg in history:
        direction = "YOU SENT" if msg.direction == "outbound" else "THEY SENT"
        parts.append(f"[{direction}]\nSubject: {msg.subject}\n{msg.body_text}\n")
    return "\n---\n".join(parts)


class Composer:
    def __init__(self, config: AgentConfig):
        """Initialize Anthropic client."""
        self._client = anthropic.Anthropic()
        self._model = config.anthropic_model
        self._operator = config.operator

    async def compose_initial_email(self, brand: Brand) -> ComposedEmail:
        """Generate the first outreach email to a brand."""
        system_prompt = INITIAL_EMAIL_SYSTEM_PROMPT.format(
            name=self._operator.name,
            interests=", ".join(self._operator.interests),
            tone=self._operator.tone_description,
            brand_name=brand.name,
            brand_category=brand.category or "general",
            products_owned=", ".join(brand.products_owned),
            why_i_like_them=brand.why_i_like_them or "",
            notes=brand.notes or "None",
        )

        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=1024,
                temperature=0.9,
                system=system_prompt,
                messages=[
                    {
                        "role": "user",
                        "content": "Write the fan appreciation email now.",
                    }
                ],
            )

            text = response.content[0].text
            parsed = _parse_llm_json(text)

            return ComposedEmail(
                subject=parsed["subject"],
                body=parsed["body"],
            )
        except Exception as e:
            logger.exception("Failed to compose initial email for %s", brand.name)
            raise

    async def compose_reply(
        self,
        brand: Brand,
        thread_history: list[EmailThread],
        classification: ReplyClassification,
    ) -> ComposedEmail:
        """Generate a contextual reply to an ongoing conversation."""
        shipping_address = (
            self._operator.shipping_address
            if classification == ReplyClassification.OFFER
            else "NOT APPLICABLE — do not include address"
        )

        system_prompt = REPLY_SYSTEM_PROMPT.format(
            name=self._operator.name,
            thread_history=_format_thread_history(thread_history),
            classification=classification.value,
            interests=", ".join(self._operator.interests),
            tone=self._operator.tone_description,
            brand_name=brand.name,
            products_owned=", ".join(brand.products_owned),
            why_i_like_them=brand.why_i_like_them or "",
            shipping_address=shipping_address,
        )

        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=1024,
                temperature=0.7,
                system=system_prompt,
                messages=[
                    {
                        "role": "user",
                        "content": "Write the reply now.",
                    }
                ],
            )

            text = response.content[0].text
            parsed = _parse_llm_json(text)

            return ComposedEmail(
                subject="",  # Inherited from thread
                body=parsed["body"],
                needs_escalation=parsed.get("needs_escalation", False),
                escalation_reason=parsed.get("escalation_reason"),
            )
        except Exception as e:
            logger.exception("Failed to compose reply for %s", brand.name)
            raise
