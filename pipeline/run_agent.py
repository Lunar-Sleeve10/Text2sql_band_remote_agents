"""
band/run_agent.py — Launch one Band agent by role.

Run this once per role (four processes total) to bring the full multi-agent
team online in Band:

    python -m pipeline.run_agent --role orchestrator
    python -m pipeline.run_agent --role sql_engineer
    python -m pipeline.run_agent --role reviewer
    python -m pipeline.run_agent --role reporting_agent

Each process connects as a separate remote agent using credentials from
agent_config.yaml (keyed by role) and the platform URLs from .env. The agents
coordinate in a Band chat room via @mention handoffs (see band/adapter.py).

Requires the Band SDK:  pip install "band-sdk[pydantic-ai]"
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

from dotenv import load_dotenv

from pipeline.adapter import VALID_ROLES, Text2SQLBandAdapter

logger = logging.getLogger(__name__)

# agent_config.yaml keys are the short role names; reporting_agent maps to
# the "reporting" config key for convenience.
ROLE_TO_CONFIG_KEY = {
    "orchestrator": "orchestrator",
    "sql_engineer": "sql_engineer",
    "reviewer": "reviewer",
    "reporting_agent": "reporting",
}


def _load_band_sdk():
    try:
        from band import Agent  # type: ignore
        from band.config import load_agent_config  # type: ignore
        return Agent, load_agent_config
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Band SDK not installed. Run:\n"
            '    pip install "band-sdk[pydantic-ai]"\n'
            f"(import error: {exc})"
        )


async def run_role(role: str) -> None:
    Agent, load_agent_config = _load_band_sdk()

    config_key = ROLE_TO_CONFIG_KEY[role]
    agent_id, api_key = load_agent_config(config_key)

    adapter = Text2SQLBandAdapter(role=role)

    agent = Agent.create(
        adapter=adapter,
        agent_id=agent_id,
        api_key=api_key,
        ws_url=os.getenv("THENVOI_WS_URL"),
        rest_url=os.getenv("THENVOI_REST_URL"),
    )

    logger.info("Starting Band agent role=%s (config=%s). Ctrl+C to stop.",
                role, config_key)
    await agent.run()


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Launch one Band agent by role.")
    parser.add_argument(
        "--role",
        required=True,
        choices=sorted(VALID_ROLES),
        help="Which agent role this process runs.",
    )
    args = parser.parse_args()

    try:
        asyncio.run(run_role(args.role))
    except KeyboardInterrupt:
        logger.info("Shutting down role=%s", args.role)
        sys.exit(0)


if __name__ == "__main__":
    main()
