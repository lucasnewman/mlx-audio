"""Run optional LLaDA delegation handlers outside the audio and MLX threads."""

import asyncio
import inspect
import json
import sys
from collections.abc import Awaitable, Callable
from queue import Empty, SimpleQueue
from threading import Event, Thread

DelegationCallback = Callable[[str], str | None | Awaitable[str | None]]


async def _invoke(callback, content):
    result = callback(content)
    if inspect.isawaitable(result):
        result = await result
    if result is not None and not isinstance(result, str):
        raise TypeError("on_delegation must return a string or None")
    return result


class DelegationWorker:
    """One ordered queue per call. Only the inference thread consumes feedback."""

    def __init__(self, callback: DelegationCallback):
        if not callable(callback):
            raise TypeError("on_delegation must be callable")
        self.callback = callback
        self.requests = SimpleQueue()
        self.results = SimpleQueue()
        self.closed = Event()
        self.thread = None

    def submit(self, content):
        if self.thread is None:
            self.thread = Thread(target=self._run, name="llada-delegation", daemon=True)
            self.thread.start()
        self.requests.put(content)

    def _run(self):
        with asyncio.Runner() as runner:
            for number, content in enumerate(iter(self.requests.get, None), 1):
                if self.closed.is_set():
                    break
                task = {
                    "task_id": f"task_{number}",
                    "revision": 1,
                    "type": "task_event",
                }
                try:
                    result = runner.run(_invoke(self.callback, content))
                    if not result or not result.strip():
                        continue
                    task.update(
                        status="completed",
                        result=result,
                        result_is_summary=True,
                        message="Report the result to the user.",
                    )
                except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
                    # User callbacks can raise provider-specific errors. Keep
                    # the worker alive without exposing their credentials.
                    print(
                        f"[llada] on_delegation failed ({type(exc).__name__})",
                        file=sys.stderr,
                        flush=True,
                    )
                    task.update(status="failed", message="The background task failed.")
                if not self.closed.is_set():
                    self.results.put(task)

    def poll(self):
        try:
            task = self.results.get_nowait()
        except Empty:
            return ""
        # The Thinker consumes newline-delimited task events. Escape token
        # boundaries in data so a result cannot close the ChatML message.
        return json.dumps(task, ensure_ascii=False).replace("<", r"\u003c") + "\n"

    def close(self):
        # Never wait for a slow service on hangup. Discard queued work and
        # ignore the return value of a callback that is already running.
        self.closed.set()
        self.requests.put(None)
