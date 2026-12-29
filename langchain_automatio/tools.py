"""The tools."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Literal
from urllib.parse import quote
from uuid import uuid4

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool
from langchain_core.utils import secret_from_env
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from langchain_automatio.client import AutomatioError, arequest, request, tool_data


class _AutomatioTool(BaseTool):
    model_config = ConfigDict(populate_by_name=True)

    automatio_api_key: SecretStr = Field(
        alias="api_key",
        default_factory=secret_from_env("AUTOMATIO_API_KEY", default=""),
    )
    """An Automatio API key. Default: the environment variable ``AUTOMATIO_API_KEY``."""

    handle_tool_error: Any = True

    @property
    def _key(self) -> str:
        return self.automatio_api_key.get_secret_value()

    def _call(self, tool: str, params: dict[str, Any]) -> dict[str, Any]:
        return tool_data(
            request(
                "POST",
                "/query",
                key=self._key,
                body={"tool": tool, "params": params},
                repeatable=False,
            )
        )

    async def _acall(self, tool: str, params: dict[str, Any]) -> dict[str, Any]:
        return tool_data(
            await arequest(
                "POST",
                "/query",
                key=self._key,
                body={"tool": tool, "params": params},
                repeatable=False,
            )
        )


class ResearchInput(BaseModel):
    """Input of :class:`AutomatioResearch`."""

    goal: str = Field(
        min_length=1,
        description="What should be found out, with every fact the agent needs. It does not see this conversation.",
    )


class AutomatioResearch(_AutomatioTool):
    """Gives a goal to a separate Automatio agent and waits for its written answer.

    Example:
        .. code-block:: python

            from langchain_automatio import AutomatioResearch

            AutomatioResearch().invoke({"goal": "Which three heat pump makers led the German market in 2025?"})
    """

    name: str = "automatio_research"
    description: str = (
        "Give a web research task to a separate agent and get its written answer. It searches, opens pages and "
        "reads them in its own context. Suited to work that takes many searches and pages. It can take several minutes."
    )
    args_schema: type[BaseModel] = ResearchInput

    max_wait: float = 600.0
    """Seconds to wait for the answer. A task that takes longer keeps running, and its id is returned."""
    poll_interval: float = 5.0
    """Seconds between two looks at the task."""

    @staticmethod
    def _start(goal: str) -> dict[str, Any]:
        # One key for this call: a repeat after a network failure returns the same task.
        return {"goal": goal, "idempotencyKey": f"langchain-{uuid4()}"}

    @staticmethod
    def _path(started: dict[str, Any]) -> str:
        job = started.get("jobId")
        if not isinstance(job, str) or not job:
            msg = "Automatio returned an answer without a task id."
            raise AutomatioError(msg)
        return f"/agent/{quote(job, safe='')}"

    @staticmethod
    def _result(started: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
        return {
            "task_id": started["jobId"],
            "status": task.get("status"),
            "answer": task.get("result"),
            "credits_spent": task.get("creditsSpent", 0),
        }

    def _over(self, task: dict[str, Any], deadline: float) -> bool:
        return (
            task.get("status") != "running"
            or time.monotonic() + self.poll_interval > deadline
        )

    def _run(
        self, goal: str, run_manager: CallbackManagerForToolRun | None = None
    ) -> dict[str, Any]:
        deadline = time.monotonic() + self.max_wait
        started = request("POST", "/agent", key=self._key, body=self._start(goal))
        path = self._path(started)
        while not self._over(task := request("GET", path, key=self._key), deadline):
            time.sleep(self.poll_interval)
        return self._result(started, task)

    async def _arun(
        self, goal: str, run_manager: AsyncCallbackManagerForToolRun | None = None
    ) -> dict[str, Any]:
        deadline = time.monotonic() + self.max_wait
        started = await arequest(
            "POST", "/agent", key=self._key, body=self._start(goal)
        )
        path = self._path(started)
        while not self._over(  # noqa: ASYNC110 (it waits for a task on a server)
            task := await arequest("GET", path, key=self._key), deadline
        ):
            await asyncio.sleep(self.poll_interval)
        return self._result(started, task)


class SearchInput(BaseModel):
    """Input of :class:`AutomatioSearch`."""

    query: str = Field(min_length=1, description="The words to search for.")
    country: str | None = Field(
        default=None,
        pattern="^[A-Za-z]{2}$",
        description="Two-letter country code for local results, for example de.",
    )


class AutomatioSearch(_AutomatioTool):
    """Searches the web."""

    name: str = "automatio_search"
    description: str = (
        "Search the web. Returns the title, address and a short preview of each page."
    )
    args_schema: type[BaseModel] = SearchInput

    @staticmethod
    def _params(query: str, country: str | None) -> dict[str, Any]:
        return {"query": query, **({"country": country} if country else {})}

    @staticmethod
    def _results(data: dict[str, Any]) -> list[dict[str, Any]]:
        fields = ("title", "url", "description", "date")
        return [
            {field: row[field] for field in fields if row.get(field)}
            for row in data.get("results") or []
        ]

    def _run(
        self,
        query: str,
        country: str | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> list[dict[str, Any]]:
        return self._results(self._call("web_search", self._params(query, country)))

    async def _arun(
        self,
        query: str,
        country: str | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> list[dict[str, Any]]:
        return self._results(
            await self._acall("web_search", self._params(query, country))
        )


class ReadPageInput(BaseModel):
    """Input of :class:`AutomatioReadPage`."""

    url: str = Field(pattern="^https?://", description="The full address of the page.")


class AutomatioReadPage(_AutomatioTool):
    """Reads one page as Markdown."""

    name: str = "automatio_read_page"
    description: str = (
        "Read one web page. Returns its title and main content as Markdown."
    )
    args_schema: type[BaseModel] = ReadPageInput

    @staticmethod
    def _page(data: dict[str, Any]) -> dict[str, Any]:
        return {field: data.get(field) for field in ("url", "title", "content")}

    def _run(
        self, url: str, run_manager: CallbackManagerForToolRun | None = None
    ) -> dict[str, Any]:
        return self._page(self._call("web_read_url", {"url": url}))

    async def _arun(
        self, url: str, run_manager: AsyncCallbackManagerForToolRun | None = None
    ) -> dict[str, Any]:
        return self._page(await self._acall("web_read_url", {"url": url}))


class ScreenshotInput(BaseModel):
    """Input of :class:`AutomatioScreenshot`."""

    url: str = Field(pattern="^https?://", description="The full address of the page.")
    device: Literal["desktop", "tablet", "mobile"] = "desktop"
    full_page: bool = Field(
        default=False, description="The whole page and not only the first screen."
    )


class AutomatioScreenshot(_AutomatioTool):
    """Takes a picture of a page and returns a link to it."""

    name: str = "automatio_screenshot"
    description: str = "Take a screenshot of a web page. Returns a link to the picture and when the link stops working."
    args_schema: type[BaseModel] = ScreenshotInput

    @staticmethod
    def _picture(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "screenshot_url": data.get("screenshotUrl"),
            "title": data.get("title"),
            "expires_at": data.get("expiresAt"),
        }

    def _run(
        self,
        url: str,
        device: str = "desktop",
        full_page: bool = False,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        return self._picture(
            self._call(
                "web_screenshot", {"url": url, "device": device, "fullPage": full_page}
            )
        )

    async def _arun(
        self,
        url: str,
        device: str = "desktop",
        full_page: bool = False,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        return self._picture(
            await self._acall(
                "web_screenshot", {"url": url, "device": device, "fullPage": full_page}
            )
        )
