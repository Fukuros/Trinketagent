"""FreeAgent entrypoint. Loads config, initializes all modules, starts scheduler."""

import asyncio
import logging
import sys

from src.constants import load_config
from src.composer import Composer
from src.database import Database
from src.discord import DiscordNotifier
from src.inbox import InboxMonitor
from src.scheduler import FreeAgentScheduler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("data/freeagent.log"),
    ],
)
logger = logging.getLogger(__name__)


async def main():
    logger.info("FreeAgent starting up...")
    config = load_config()
    db = Database(config)
    composer = Composer(config)
    discord = DiscordNotifier(config)
    inbox = InboxMonitor(config, db)
    inbox.set_discord(discord)
    scheduler = FreeAgentScheduler(config, db, composer, inbox, discord)
    await scheduler.start()


if __name__ == "__main__":
    asyncio.run(main())
