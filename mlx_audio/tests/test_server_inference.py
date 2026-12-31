import gc
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import pytest

from mlx_audio.server_inference import (
    BaseModelExecutionAdapter,
    InferenceBroker,
    InferenceRequest,
)


def _collect(handle, timeout=2.0):
    deadline = time.time() + timeout
    chunks = []
    while time.time() < deadline:
        chunk = handle.result_queue.get(timeout=timeout)
        chunks.append(chunk)
        if chunk.kind == "done":
            return chunks
    raise TimeoutError("timed out waiting for broker results")


class SerializedAdapter(BaseModelExecutionAdapter):
    def __init__(self):
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def run_serial(self, request: InferenceRequest) -> None:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)

        time.sleep(0.05)
        request.emit_data(request.payload)

        with self.lock:
            self.active -= 1

        request.emit_done()


class ContinuousSession:
    def __init__(self):
        self.requests = []
        self.submitted_payloads = []
        self.failed = None

    @property
    def idle(self):
        return not self.requests

    def submit(self, request: InferenceRequest) -> None:
        self.submitted_payloads.append(request.payload)
        self.requests.append(request)

    def step(self) -> None:
        if not self.requests:
            return
        request = self.requests.pop(0)
        request.emit_data(("continuous", request.payload))
        request.emit_done()

    def fail(self, error: BaseException) -> None:
        self.failed = error
        for request in self.requests:
            request.emit_error(error)
            request.emit_done()
        self.requests.clear()


class ContinuousAdapter(BaseModelExecutionAdapter):
    max_batch_size = 4

    def __init__(self):
        self.sessions = []
        self.serial_payloads = []

    def supports_continuous_batch(self, request: InferenceRequest) -> bool:
        del request
        return True

    def continuous_batch_key(self, request: InferenceRequest):
        del request
        return "continuous"

    def create_continuous_batch_session(
        self,
        request: InferenceRequest,
    ) -> ContinuousSession:
        del request
        session = ContinuousSession()
        self.sessions.append(session)
        return session

    def run_serial(self, request: InferenceRequest) -> None:
        self.serial_payloads.append(request.payload)
        request.emit_data(("serial", request.payload))
        request.emit_done()


class MlxWorkerAdapter(BaseModelExecutionAdapter):
    def run_serial(self, request: InferenceRequest) -> None:
        value = int(mx.array([request.payload])[0].item())
        request.emit_data(value)
        request.emit_done()


def test_inference_broker_serializes_requests():
    broker = InferenceBroker()
    adapter = SerializedAdapter()
    broker.register_adapter("serial", adapter)

    try:
        first = broker.submit(
            endpoint_kind="serial",
            model_name="model-a",
            payload="first",
        )
        second = broker.submit(
            endpoint_kind="serial",
            model_name="model-a",
            payload="second",
        )

        assert _collect(first)[0].payload == "first"
        assert _collect(second)[0].payload == "second"
        assert adapter.max_active == 1
    finally:
        broker.stop_and_join()


def test_inference_broker_initializes_thread_local_mlx_streams():
    broker = InferenceBroker()
    broker.register_adapter("mlx", MlxWorkerAdapter())

    try:
        handle = broker.submit(
            endpoint_kind="mlx",
            model_name="model-a",
            payload=42,
        )

        chunks = _collect(handle)
        assert chunks[0].kind == "data"
        assert chunks[0].payload == 42
    finally:
        broker.stop_and_join()


@pytest.mark.parametrize("operation", ["new_stream", "set_default_stream"])
@pytest.mark.parametrize("fail_at", [1, 2])
def test_broker_finishes_requests_when_stream_setup_fails(
    monkeypatch, operation, fail_at
):
    started = threading.Event()
    release = threading.Event()

    original = getattr(mx, operation)
    calls = 0

    def fail_stream_setup(value):
        nonlocal calls
        calls += 1
        if calls != fail_at:
            return original(value)
        started.set()
        assert release.wait(timeout=5)
        raise RuntimeError("stream setup failed")

    monkeypatch.setattr(mx, operation, fail_stream_setup)
    broker = InferenceBroker()
    broker.register_adapter("serial", SerializedAdapter())

    def submit():
        return broker.submit(endpoint_kind="serial", model_name="model", payload=None)

    try:
        assert started.wait(timeout=2)
        pending, cancelled = submit(), submit()
        cancelled.cancel()
        release.set()

        chunks = _collect(pending)
        assert [chunk.kind for chunk in chunks] == ["error", "done"]
        assert "stream setup failed" in str(chunks[0].error)
        assert [chunk.kind for chunk in _collect(cancelled)] == ["done"]
        with pytest.raises(RuntimeError, match="stream setup failed"):
            submit()
    finally:
        release.set()
        broker.stop_and_join()


def test_inference_broker_routes_continuous_batch_sessions():
    broker = InferenceBroker(idle_poll_s=0.01)
    adapter = ContinuousAdapter()
    broker.register_adapter("continuous", adapter)

    try:
        first = broker.submit(
            endpoint_kind="continuous",
            model_name="model-a",
            payload="first",
        )
        second = broker.submit(
            endpoint_kind="continuous",
            model_name="model-a",
            payload="second",
        )

        assert _collect(first)[0].payload == ("continuous", "first")
        assert _collect(second)[0].payload == ("continuous", "second")
        assert adapter.serial_payloads == []
        assert [
            payload
            for session in adapter.sessions
            for payload in session.submitted_payloads
        ] == [
            "first",
            "second",
        ]
    finally:
        broker.stop_and_join()


def test_inference_broker_clears_cache_when_continuous_session_drains(monkeypatch):
    broker = InferenceBroker(idle_poll_s=0.01)
    adapter = ContinuousAdapter()
    broker.register_adapter("continuous", adapter)
    cleared = threading.Event()

    def clear_cache():
        if adapter.sessions and adapter.sessions[-1].idle:
            cleared.set()

    monkeypatch.setattr(mx, "clear_cache", clear_cache)

    try:
        handle = broker.submit(
            endpoint_kind="continuous",
            model_name="model-a",
            payload="first",
        )

        assert _collect(handle)[0].payload == ("continuous", "first")
        assert cleared.wait(timeout=2)
    finally:
        broker.stop_and_join()


@pytest.fixture
def blocked_broker():
    started = threading.Event()
    release = threading.Event()

    class BlockingAdapter(BaseModelExecutionAdapter):
        def run_serial(self, request):
            started.set()
            release.wait(timeout=5)
            request.emit_done()

    broker = InferenceBroker()
    broker.register_adapter("block", BlockingAdapter())
    try:
        broker.submit(endpoint_kind="block", model_name="model", payload=None)
        assert started.wait(timeout=2)
        yield broker, release
    finally:
        release.set()
        broker.stop_and_join()


@pytest.mark.parametrize(
    "failure",
    [
        "supports_continuous_batch",
        "continuous_batch_key",
        "supports_batch",
        "candidate",
    ],
)
def test_broker_survives_batch_capability_error(blocked_broker, failure, capsys):
    class Adapter(SerializedAdapter):
        max_batch_size = 2

        def supports_continuous_batch(self, request):
            if request.payload == "supports_continuous_batch":
                raise RuntimeError(failure)
            return request.payload == "continuous_batch_key"

        def continuous_batch_key(self, request):
            raise RuntimeError(failure)

        def supports_batch(self, request):
            if request.payload in ("supports_batch", "candidate"):
                raise RuntimeError(failure)
            return True

    broker, release = blocked_broker
    broker.register_adapter("test", Adapter())

    def submit(payload):
        return broker.submit(endpoint_kind="test", model_name="model", payload=payload)

    if failure == "candidate":
        first = submit("first")
    failed = submit(failure)
    release.set()

    chunks = _collect(failed)
    assert [chunk.kind for chunk in chunks] == ["error", "done"]
    assert isinstance(chunks[0].error, RuntimeError)
    assert str(chunks[0].error) == failure
    assert f"RuntimeError: {failure}" in capsys.readouterr().err
    if failure == "candidate":
        assert _collect(first)[0].payload == "first"
    assert _collect(submit("next"))[0].payload == "next"


def test_cancelled_pending_request_wakes_consumer(blocked_broker):
    broker, release = blocked_broker
    broker.register_adapter("serial", SerializedAdapter())
    handle = broker.submit(
        endpoint_kind="serial", model_name="model", payload="pending"
    )
    waiting = threading.Event()

    def consume():
        waiting.set()
        return handle.result_queue.get(timeout=2)

    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(consume)
        assert waiting.wait(timeout=2)
        handle.cancel()
        release.set()
        assert result.result(timeout=2).kind == "done"
    assert handle.result_queue.empty()


def test_shutdown_finishes_pending_and_queued_requests(blocked_broker):
    broker, release = blocked_broker
    running = threading.Event()

    class WaitForShutdown(BaseModelExecutionAdapter):
        def run_serial(self, request):
            running.set()
            assert broker._stop.wait(timeout=5)
            request.emit_done()

    broker.register_adapter("wait", WaitForShutdown())

    def submit():
        return broker.submit(endpoint_kind="wait", model_name="model", payload=None)

    # The first dispatch leaves its siblings in the worker's local pending list.
    active = submit()
    pending, cancelled_pending = submit(), submit()
    release.set()
    assert running.wait(timeout=2)
    queued, cancelled_queued = submit(), submit()
    cancelled_pending.cancel()
    cancelled_queued.cancel()
    broker.stop_and_join()

    assert [chunk.kind for chunk in _collect(active)] == ["done"]
    for handle in (cancelled_pending, cancelled_queued):
        assert handle.result_queue.get_nowait().kind == "done"
        assert handle.result_queue.empty()
    for handle in (pending, queued):
        error = handle.result_queue.get_nowait()
        assert error.kind == "error"
        assert isinstance(error.error, RuntimeError)
        assert handle.result_queue.get_nowait().kind == "done"
        assert handle.result_queue.empty()


def test_broker_rejects_submissions_after_shutdown():
    broker = InferenceBroker()
    broker.register_adapter("serial", SerializedAdapter())
    broker.stop_and_join()
    with pytest.raises(RuntimeError, match="stopped"):
        broker.submit(endpoint_kind="serial", model_name="model", payload=None)


def test_idle_broker_releases_completed_request():
    class Model:
        pass

    broker = InferenceBroker()
    broker.register_adapter("serial", SerializedAdapter())
    released = threading.Event()
    model = Model()
    model_ref = weakref.ref(model, lambda _: released.set())
    try:
        handle = broker.submit(
            endpoint_kind="serial", model_name="model", payload=model
        )
        del model
        _collect(handle)
        gc.collect()
        assert released.wait(timeout=2)
        assert model_ref() is None
    finally:
        broker.stop_and_join()
