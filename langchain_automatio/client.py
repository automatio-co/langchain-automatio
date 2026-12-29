"""HTTP calls to the Automatio API."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
from langchain_core.tools import ToolException

BASE_URL = "https://automatio.ai/api/v1"
KEYS_URL = "https://automatio.ai/integrations?tab=api-keys"
TIMEOUT_SECONDS = 60.0
MAX_TRIES = 3


class AutomatioError(ToolException):
    """A refused or failed call. The message says what to do about it."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _headers(key: str) -> dict[str, str]:
    key = key.strip()
    if not key:
        msg = f"Set AUTOMATIO_API_KEY or pass api_key. Create a key at {KEYS_URL}."
        raise AutomatioError(msg)
    if not (key.isascii() and key.isprintable()):
        msg = f"The Automatio API key holds a character no key has. Copy it again from {KEYS_URL}."
        raise AutomatioError(msg)
    return {"authorization": f"Bearer {key}", "accept": "application/json"}


def _refusal(response: httpx.Response) -> AutomatioError:
    try:
        body = response.json()
    except ValueError:
        body = None
    body = body if isinstance(body, dict) else {}
    said = (
        body.get("error")
        if isinstance(body.get("error"), str)
        else "The call was refused."
    )
    remedy = body.get("remedy")
    remedy = remedy if isinstance(remedy, dict) else {}
    fix = [
        part
        for part in (remedy.get("action"), remedy.get("url"))
        if isinstance(part, str)
    ]
    message = " ".join([f"Automatio ({response.status_code}): {said}", *fix])
    return AutomatioError(message, response.status_code)


def _read(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        msg = "Automatio returned an answer in an unexpected shape."
        raise AutomatioError(msg, response.status_code)
    return body


def _pause(
    response: httpx.Response | None, attempt: int, *, repeatable: bool
) -> float | None:
    """Seconds to wait before the next try, or None when there is none.

    A call that costs credits each time is repeated only when it was refused before it ran (429).
    """
    if attempt >= MAX_TRIES:
        return None
    if response is None or response.status_code >= 500:
        return float(attempt) if repeatable else None
    if response.status_code != httpx.codes.TOO_MANY_REQUESTS:
        return None
    try:
        return min(max(float(response.headers.get("retry-after", "")), 0.0), 60.0)
    except ValueError:
        return float(attempt)


def _unreachable(error: httpx.TransportError) -> AutomatioError:
    return AutomatioError(f"Could not reach Automatio: {type(error).__name__}")


def request(
    method: str,
    path: str,
    *,
    key: str,
    body: dict[str, Any] | None = None,
    repeatable: bool = True,
) -> dict[str, Any]:
    """Send one request and return the JSON object it answers with."""
    headers = _headers(key)
    # httpx follows no redirects by default, so the key goes to automatio.ai only.
    with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
        attempt = 1
        while True:
            response, failure = None, None
            try:
                response = client.request(
                    method, BASE_URL + path, json=body, headers=headers
                )
            except httpx.TransportError as error:
                failure = _unreachable(error)
            if response is not None and response.is_success:
                return _read(response)
            pause = _pause(response, attempt, repeatable=repeatable)
            if pause is None:
                raise failure or _refusal(response)  # type: ignore[arg-type]
            time.sleep(pause)
            attempt += 1


async def arequest(
    method: str,
    path: str,
    *,
    key: str,
    body: dict[str, Any] | None = None,
    repeatable: bool = True,
) -> dict[str, Any]:
    """The same as :func:`request`, without blocking the event loop."""
    headers = _headers(key)
    async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
        attempt = 1
        while True:
            response, failure = None, None
            try:
                response = await client.request(
                    method, BASE_URL + path, json=body, headers=headers
                )
            except httpx.TransportError as error:
                failure = _unreachable(error)
            if response is not None and response.is_success:
                return _read(response)
            pause = _pause(response, attempt, repeatable=repeatable)
            if pause is None:
                raise failure or _refusal(response)  # type: ignore[arg-type]
            await asyncio.sleep(pause)
            attempt += 1


def tool_data(answer: dict[str, Any]) -> dict[str, Any]:
    """The ``data`` of a data tool's answer."""
    data = answer.get("data")
    if answer.get("success") is False or not isinstance(data, dict):
        said = answer.get("error")
        raise AutomatioError(
            said
            if isinstance(said, str)
            else "Automatio returned an answer without data."
        )
    return data
