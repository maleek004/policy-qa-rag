"""FastAPI app: GET /health and POST /ask, with every error shaped as {"error": "..."}."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from policy_qa.answerer import Answerer, ProviderError
from policy_qa.config import get_answer_timeout
from policy_qa.schemas import AskRequest, AskResponse, ErrorResponse

logger = logging.getLogger("policy_qa")


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content=ErrorResponse(error=message).model_dump())


def describe_validation_error(exc: RequestValidationError) -> str:
    """Turn FastAPI's list of errors into one short message, e.g. 'question: Field required'."""
    first = exc.errors()[0] if exc.errors() else {}
    if first.get("type") == "json_invalid":
        return "Request body must be valid JSON."
    field = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
    message = first.get("msg", "Invalid request.")
    message = message.removeprefix("Value error, ")
    return f"{field}: {message}" if field else message


def create_app(answerer: Answerer | None = None, answer_timeout: float | None = None) -> FastAPI:
    """With no answerer given, the real Gemini answerer is built when the server starts (tests pass their own)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Runs once at startup, before the first request. Building here rather than at import means importing
        # this module never needs a key, and a missing key stops the server at once with a clear message.
        if app.state.answerer is None:
            from policy_qa.gemini_answerer import build_gemini_answerer

            app.state.answerer = build_gemini_answerer()
            logger.info("Gemini answerer ready")
        yield

    app = FastAPI(title="Policy Q&A Assistant", version="0.1.0", lifespan=lifespan)
    app.state.answerer = answerer
    app.state.answer_timeout = answer_timeout if answer_timeout is not None else get_answer_timeout()

    # FastAPI's default is 422 {"detail": [...]}; the contract wants {"error": "..."}.
    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error(422, describe_validation_error(exc))

    # 404s, 405s and any other HTTPException get the same shape.
    @app.exception_handler(StarletteHTTPException)
    async def on_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return error(exc.status_code, str(exc.detail))

    # Safety net: anything that escapes the endpoint is still a JSON 500, never an HTML traceback.
    @app.exception_handler(Exception)
    async def on_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return error(500, "Internal server error.")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask")
    async def ask(request: AskRequest) -> JSONResponse:
        question = request.question  # exactly as received; never stripped or rewritten
        try:
            # The answerer is synchronous (HTTP calls to the model). Run it in a worker thread so the
            # timeout can fire and the server stays responsive to other requests.
            result = await asyncio.wait_for(
                asyncio.to_thread(app.state.answerer.answer, question),
                timeout=app.state.answer_timeout,
            )
            # Re-validate the whole response: a self-contradicting answer becomes a 500, not a bad 200.
            response = AskResponse(question=question, **result.model_dump())
        except TimeoutError:
            logger.error("Answerer timed out after %.1f s", app.state.answer_timeout)
            return error(500, "The answer took too long to generate.")
        except ProviderError:
            logger.exception("Model provider failed")
            return error(500, "The model provider is unavailable.")
        except ValidationError:
            logger.exception("Answerer returned an invalid answer")
            return error(500, "The assistant produced an invalid answer.")
        except Exception:
            logger.exception("Unexpected error while answering")
            return error(500, "Internal server error.")

        # Field order follows the contract: question, answered, answer, citations.
        return JSONResponse(
            status_code=200,
            content={"question": response.question, **response.model_dump(exclude={"question"})},
        )

    return app


app = create_app()
