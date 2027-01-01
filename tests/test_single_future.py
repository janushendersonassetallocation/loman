"""Compare direct thread-pool waiting with the original FIRST_COMPLETED path."""

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from threading import Event, get_ident

import pytest

import loman.computeengine as engine
from loman import Computation, States


class CustomPool(ThreadPoolExecutor):
    """A user executor retaining the general wait protocol."""


@pytest.fixture
def waits(monkeypatch):
    """Count registrations without changing completion order."""
    sizes = []
    original = engine.wait

    def record(futures, **kwargs):
        """Record each batch size."""
        sizes.append(len(futures))
        return original(futures, **kwargs)

    monkeypatch.setattr(engine, "wait", record)
    return sizes


@pytest.mark.parametrize("raise_exceptions", [False, True])
def test_single_future_equivalence(waits, raise_exceptions):
    """Compare failures, recovery, notifications and thread boundaries on both paths."""
    caller = get_ident()

    def exercise(pool):
        """Run a failing chain, repair its input and recompute."""
        events = []
        workers = []
        converters = []

        def divide(x):
            """Run on the worker, even when it is the sole job."""
            workers.append(get_ident())
            return 12 // x

        def convert(value):
            """Conversion stays on the calling thread."""
            converters.append(get_ident())
            return value + 1

        with pool(1) as executor:
            comp = Computation(default_executor=executor)
            comp.add_node("x", value=0)
            comp.add_node("quotient", divide, converter=convert)
            comp.add_node("total", lambda quotient: quotient * 2)
            comp.subscribe(
                lambda event: events.append((event.revision, event.changed_nodes, event.states, get_ident()))
            )
            if raise_exceptions:
                with pytest.raises(ZeroDivisionError):
                    comp.compute_all(raise_exceptions=True)
            else:
                comp.compute_all()
            assert comp.state("quotient") == States.ERROR
            assert isinstance(comp.value("quotient").exception, ZeroDivisionError)
            comp.insert("x", 3)
            comp.compute("total", raise_exceptions=raise_exceptions)
            assert comp.value("total") == 10
            assert comp.get_timing("quotient").duration >= 0
            assert len(workers) == 2
            assert caller not in workers
            assert converters == [caller]
            assert events
            assert all(event[-1] == caller for event in events)
            return events

    expected = exercise(CustomPool)
    assert waits == [1, 1, 1]
    waits.clear()
    assert exercise(ThreadPoolExecutor) == expected
    assert not waits


def test_branch_after_single_job(waits):
    """A second runnable sibling must restore waiting for competing futures."""
    comp = Computation()
    comp.add_node("source", lambda: 3)
    comp.add_node("left", lambda source: source + 1)
    comp.add_node("right", lambda source: source + 2)
    comp.add_node("total", lambda left, right: left + right)
    comp.compute_all(raise_exceptions=True)
    assert waits[0] == 2
    assert comp.value("total") == 9


def test_named_custom_executor(waits):
    """Choose the protocol from the executor used for each submission."""
    with CustomPool(1) as custom:
        comp = Computation(executor_map={"custom": custom})
        comp.add_node("source", lambda: 3)
        comp.add_node("middle", lambda source: source * 2, executor="custom")
        comp.add_node("total", lambda middle: middle + 1)
        comp.compute_all(raise_exceptions=True)
        assert waits == [1]
        assert comp.value("total") == 7


@pytest.mark.parametrize("worker_finished", [False, True])
def test_interrupted_wait_keeps_job_retryable(monkeypatch, worker_finished):
    """A caller deadline can fire before or concurrently with worker completion."""
    release = Event()
    deadline = TimeoutError("caller deadline")
    original = Future.result

    def interrupt(future):
        """Simulate an exception in the waiting thread without OS signals or sleeps."""
        if worker_finished:
            release.set()
            original(future, timeout=5)
        else:
            assert not future.done()
        raise deadline

    def job():
        """Keep the worker pending until the test allows it to finish."""
        assert release.wait(timeout=10)
        return 42

    with ThreadPoolExecutor(1) as executor:
        comp = Computation(default_executor=executor)
        comp.add_node("job", job)
        comp.add_node("child", lambda job: job + 1)
        events = []
        comp.subscribe(events.append)
        try:
            with monkeypatch.context() as patch:
                patch.setattr(Future, "result", interrupt)
                with pytest.raises(TimeoutError, match="caller deadline") as caught:
                    comp.compute_all(raise_exceptions=True)
        finally:
            release.set()
        assert caught.value is deadline
        assert comp.state("job") == States.COMPUTABLE
        assert not any(States.ERROR in event.states.values() for event in events)
        comp.compute_all(raise_exceptions=True)
        assert comp.value("child") == 43


def test_worker_timeout_still_marks_error():
    """A deadline raised by the node itself is a genuine node failure."""
    failure = TimeoutError("worker deadline")

    def job():
        """Fail inside the worker."""
        raise failure

    comp = Computation()
    comp.add_node("job", job)
    with pytest.raises(TimeoutError, match="worker deadline") as caught:
        comp.compute_all(raise_exceptions=True)
    assert caught.value is failure
    assert comp.state("job") == States.ERROR
    assert comp.value("job").exception is failure


def test_cancelled_future_is_a_node_error(monkeypatch):
    """Cancellation is a terminal result even though no worker exception is stored."""
    cancelled = Future()
    assert cancelled.cancel()
    assert not cancelled.set_running_or_notify_cancel()
    comp = Computation()
    monkeypatch.setattr(comp.default_executor, "submit", lambda *_args: cancelled)
    comp.add_node("job", lambda: 42)
    with pytest.raises(CancelledError):
        comp.compute_all()
    assert comp.state("job") == States.ERROR
    assert isinstance(comp.value("job").exception, CancelledError)
