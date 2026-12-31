"""Local mock lookup for LLaDA3.0-Live. Run from the repository root.

python -m mlx_audio.sts.live --model inclusionAI/LLaDA3.0-Live \
    --debug --on-delegation examples.llada3_live_delegation:handle
"""

import asyncio


async def handle(request: str) -> str | None:
    """Ask for a flight lookup to hear the model report a simulated result."""
    if "flight" not in request.lower():
        return None
    await asyncio.sleep(1)
    return "Demo result. Flight 42 departs at noon and takes five hours."
