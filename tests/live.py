"""The tools on the live API: python tests/live.py <file with a task key> <file with a data key>"""

import asyncio
import sys
from pathlib import Path

from langchain_automatio import (
    AutomatioReadPage,
    AutomatioResearch,
    AutomatioScreenshot,
    AutomatioSearch,
)

task, data = (Path(p).read_text().strip() for p in sys.argv[1:3])


async def main() -> None:
    page = {"url": "https://example.com"}
    results = await asyncio.gather(
        AutomatioResearch(api_key=task).ainvoke(
            {"goal": "Reply with the word ok. Use no tools."}
        ),
        AutomatioSearch(api_key=data).ainvoke({"query": "heat pumps", "country": "de"}),
        AutomatioReadPage(api_key=data).ainvoke(page),
        AutomatioScreenshot(api_key=data).ainvoke({**page, "device": "mobile"}),
    )
    results.append(AutomatioReadPage(api_key=data).invoke(page))
    for result in results:
        print(str(result)[:170])


asyncio.run(main())
