"""Start the service: `uv run python -m policy_qa` (port 8000, or $PORT)."""

import logging

import uvicorn

from policy_qa.config import get_host, get_port, load_env


def main() -> None:
    load_env()  # so PORT and HOST in .env apply too
    # Show the service's own warnings (retries, repaired quotes, refusals after a failed check) next to uvicorn's.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s: %(message)s")
    uvicorn.run("policy_qa.app:app", host=get_host(), port=get_port())


if __name__ == "__main__":
    main()
