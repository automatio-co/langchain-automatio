"""Requests are answered at the transport, so the real client, headers and bodies run."""

import json

import httpx
import pytest
from langchain_core.messages import ToolCall
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_automatio import (
    AutomatioReadPage,
    AutomatioResearch,
    AutomatioScreenshot,
    AutomatioSearch,
    client,
)

KEY = "aut_test_FAKE_key"


@pytest.fixture
def api(monkeypatch):
    calls, answers = [], []

    def handle(request):
        calls.append(request)
        answer = answers[min(len(calls), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        status, body, *headers = answer
        return httpx.Response(
            status, json=body, headers=headers[0] if headers else None
        )

    for name in ("Client", "AsyncClient"):
        real = getattr(httpx, name)
        monkeypatch.setattr(
            client.httpx,
            name,
            lambda real=real, **kw: real(transport=httpx.MockTransport(handle), **kw),
        )
    monkeypatch.setattr(client.time, "sleep", lambda _: None)

    async def no_sleep(_):
        return None

    monkeypatch.setattr(client.asyncio, "sleep", no_sleep)

    class Api:
        def __init__(self):
            self.calls = calls

        def answers(self, *list_):
            calls.clear()
            answers[:] = list_

        def body(self, n):
            return json.loads(calls[n].content)

    return Api()


async def both(tool, args):
    """The sync result and the async one."""
    return tool.invoke(args), await tool.ainvoke(args)


async def test_research_starts_waits_and_answers(api):
    tool = AutomatioResearch(api_key=KEY, poll_interval=0)
    steps = [
        (202, {"jobId": "job/1"}),
        (200, {"status": "running"}),
        (200, {"status": "completed", "result": "Three.", "creditsSpent": 9}),
    ]
    for call in (tool.invoke, None):
        api.answers(*steps)
        out = (
            call({"goal": "How many?"})
            if call
            else await tool.ainvoke({"goal": "How many?"})
        )
        assert out == {
            "task_id": "job/1",
            "status": "completed",
            "answer": "Three.",
            "credits_spent": 9,
        }
        assert str(api.calls[0].url) == "https://automatio.ai/api/v1/agent"
        assert api.calls[0].headers["authorization"] == f"Bearer {KEY}"
        assert api.calls[1].url.raw_path == b"/api/v1/agent/job%2F1"
        assert len(api.calls) == 3


async def test_a_repeated_start_keeps_its_key_and_a_new_call_gets_a_new_one(api):
    tool = AutomatioResearch(api_key=KEY)
    api.answers(
        httpx.ConnectError("reset"),
        (502, {}),
        (202, {"jobId": "a"}),
        (200, {"status": "completed"}),
    )
    tool.invoke({"goal": "Same"})
    keys = {api.body(n)["idempotencyKey"] for n in range(3)}
    assert len(keys) == 1
    api.answers((202, {"jobId": "b"}), (200, {"status": "completed"}))
    await tool.ainvoke({"goal": "Same"})
    assert api.body(0)["idempotencyKey"] not in keys


async def test_a_long_task_comes_back_running_with_its_id(api):
    api.answers(
        (202, {"jobId": "slow"}), (200, {"status": "running", "creditsSpent": 2})
    )
    out = AutomatioResearch(api_key=KEY, max_wait=0).invoke({"goal": "x"})
    assert out == {
        "task_id": "slow",
        "status": "running",
        "answer": None,
        "credits_spent": 2,
    }


async def test_data_tools(api):
    api.answers(
        (
            200,
            {
                "success": True,
                "data": {
                    "results": [
                        {"title": "T", "url": "u", "description": "d", "usage": {}}
                    ]
                },
            },
        )
    )
    for out in await both(
        AutomatioSearch(api_key=KEY), {"query": "q", "country": "de"}
    ):
        assert out == [{"title": "T", "url": "u", "description": "d"}]
    assert api.body(0) == {
        "tool": "web_search",
        "params": {"query": "q", "country": "de"},
    }
    api.answers(
        (
            200,
            {
                "success": True,
                "data": {"url": "u", "title": "T", "content": "C", "length": 1},
            },
        )
    )
    for out in await both(
        AutomatioReadPage(api_key=KEY), {"url": "https://example.com"}
    ):
        assert out == {"url": "u", "title": "T", "content": "C"}
    api.answers(
        (
            200,
            {
                "success": True,
                "data": {"screenshotUrl": "s", "title": "T", "expiresAt": "e"},
            },
        )
    )
    for out in await both(
        AutomatioScreenshot(api_key=KEY),
        {"url": "https://example.com", "full_page": True},
    ):
        assert out == {"screenshot_url": "s", "title": "T", "expires_at": "e"}
    assert api.body(1)["params"] == {
        "url": "https://example.com",
        "device": "desktop",
        "fullPage": True,
    }


async def test_a_call_that_may_have_been_charged_is_not_sent_twice(api):
    tool = AutomatioSearch(api_key=KEY)
    for answer in ((502, {"error": "Bad gateway"}), httpx.ReadTimeout("late")):
        api.answers(answer)
        tool.invoke({"query": "q"})
        assert len(api.calls) == 1
        await tool.ainvoke({"query": "q"})
        assert len(api.calls) == 2
    api.answers(
        (429, {"error": "Slow down"}, {"retry-after": "0"}),
        (200, {"success": True, "data": {"results": []}}),
    )
    assert tool.invoke({"query": "q"}) == []
    assert len(api.calls) == 2


async def test_the_model_reads_the_refusal_and_never_the_key(api):
    api.answers(
        (
            403,
            {
                "error": "This key may not run tasks.",
                "remedy": {
                    "action": "Switch on agent runs",
                    "url": "https://automatio.ai/integrations",
                },
            },
        )
    )
    call = ToolCall(
        name="automatio_research", args={"goal": "x"}, id="1", type="tool_call"
    )
    message = AutomatioResearch(api_key=KEY).invoke(call)
    assert message.status == "error"
    assert (
        "may not run tasks. Switch on agent runs https://automatio.ai"
        in message.content
    )
    assert KEY not in message.content
    assert KEY not in repr(AutomatioResearch(api_key=KEY))


@pytest.mark.parametrize("key", ["", "aut_\u00e9"])
async def test_a_missing_or_broken_key_sends_nothing(api, monkeypatch, key):
    monkeypatch.delenv("AUTOMATIO_API_KEY", raising=False)
    api.answers((200, {}))
    assert "automatio.ai/integrations" in AutomatioSearch(api_key=key).invoke(
        {"query": "q"}
    )
    assert api.calls == []


class _Standard(ToolsUnitTests):
    @property
    def tool_constructor_params(self):
        return {"api_key": KEY}

    @property
    def init_from_env_params(self):
        return {"AUTOMATIO_API_KEY": KEY}, {}, {"automatio_api_key": KEY}


class TestResearch(_Standard):
    tool_constructor = AutomatioResearch
    tool_invoke_params_example = {"goal": "How many?"}


class TestSearch(_Standard):
    tool_constructor = AutomatioSearch
    tool_invoke_params_example = {"query": "heat pumps"}


class TestReadPage(_Standard):
    tool_constructor = AutomatioReadPage
    tool_invoke_params_example = {"url": "https://example.com"}


class TestScreenshot(_Standard):
    tool_constructor = AutomatioScreenshot
    tool_invoke_params_example = {"url": "https://example.com"}
