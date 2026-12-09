"""Start the service: `uv run python -m policy_qa` (port 8000, or $PORT)."""

import uvicorn

from policy_qa.config import get_host, get_port


def main() -> None:
    uvicorn.run("policy_qa.app:app", host=get_host(), port=get_port())


if __name__ == "__main__":
    main()
