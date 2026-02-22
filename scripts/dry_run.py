"""Dry run — executes one full outbound + inbox cycle in DRY_RUN mode."""

import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.constants import AgentMode, load_config
from src.composer import Composer
from src.database import Database
from src.discord import DiscordNotifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def main():
    config = load_config()

    # Force dry run mode
    config.mode = AgentMode.DRY_RUN
    logger.info("Running in DRY_RUN mode")

    db = Database(config)
    composer = Composer(config)
    discord = DiscordNotifier(config)

    # Outbound: compose email for next queued brand
    brand = db.get_next_queued_brand()
    if brand:
        logger.info("Composing email for %s (%s)", brand.name, brand.contact_email)
        composed = await composer.compose_initial_email(brand)

        print("\n" + "=" * 60)
        print(f"TO: {brand.contact_email}")
        print(f"SUBJECT: {composed.subject}")
        print("-" * 60)
        print(composed.body)
        print("=" * 60 + "\n")

        # Post to Discord
        from src.constants import DiscordTier
        await discord.send(
            tier=DiscordTier.FYI,
            title=f"DRY RUN: Email to {brand.name}",
            description=f"**Subject:** {composed.subject}\n\n{composed.body}",
            brand_name=brand.name,
            fields={"To": brand.contact_email},
        )
        logger.info("Draft posted to Discord")
    else:
        logger.info("No queued brands to compose for")

    # Show stats
    counts = db.brand_count_by_status()
    print("\nBrand Status Summary:")
    for status, count in counts.items():
        print(f"  {status}: {count}")

    logger.info("Dry run complete")


if __name__ == "__main__":
    asyncio.run(main())
