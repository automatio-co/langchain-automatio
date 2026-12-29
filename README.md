# langchain-automatio

[Automatio](https://automatio.ai) tools for [LangChain](https://docs.langchain.com): hand web research to a separate agent, search the web, read pages and take screenshots.

```bash
pip install langchain-automatio
```

Create an API key at [automatio.ai/integrations](https://automatio.ai/integrations?tab=api-keys) and set it as `AUTOMATIO_API_KEY`, or pass `api_key="..."` to a tool. For `AutomatioResearch`, switch on agent runs for the key.

```python
from langchain.agents import create_agent
from langchain_automatio import AutomatioResearch, AutomatioSearch

agent = create_agent(
    "anthropic:claude-sonnet-5-6", tools=[AutomatioResearch(), AutomatioSearch()]
)
agent.invoke(
    {
        "messages": [
            (
                "user",
                "Which three heat pump makers led the German market in 2025? Name your sources.",
            )
        ]
    }
)
```

| Tool | What it does | Returns |
|---|---|---|
| `AutomatioResearch` | Gives a goal to a separate agent, which searches and reads in its own context | `task_id`, `status`, `answer`, `credits_spent` |
| `AutomatioSearch` | Searches the web | A list with `title`, `url`, `description`, `date` |
| `AutomatioReadPage` | Reads one page | `url`, `title`, `content` as Markdown |
| `AutomatioScreenshot` | Takes a picture of a page | `screenshot_url`, `title`, `expires_at` |

Every tool works with `invoke` and `ainvoke`. When a call is refused, the model reads the reason and what fixes it; set `handle_tool_error=False` to get an `AutomatioError` instead.

A research task can take several minutes. `AutomatioResearch(max_wait=120)` stops waiting after two minutes; the task keeps running and comes back with the status `running` and its `task_id`.

Calls spend credits of the key's owner; prices are in the [API documentation](https://automatio.ai/api-docs).
