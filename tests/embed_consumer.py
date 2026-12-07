"""Tiny embedding client for the built Aashir package.

The packaging test copies this file outside the checkout and runs it with the
installed artifact. It imports only the public facades.
"""

import json
import sys
import threading
from collections.abc import Callable, Iterator
from typing import Final, override

import httpx2
from openai import OpenAI
from pydantic import BaseModel, ConfigDict

from aashir.agent import AgentRequest, AnswerDelta, run_agent
from aashir.tools import ToolCatalog, ToolDefinition


# The class name determines provider-visible $defs and $ref keys.
class HandbookQuery(BaseModel):
    """Arguments for the fixture handbook lookup."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    topic: str


def _chunk(delta: dict[str, object], finish_reason: str | None = None) -> bytes:
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "advisor-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


_DONE: Final = b"data: [DONE]\n\n"


def _body(*chunks: bytes) -> bytes:
    return b"".join(chunks) + _DONE


def _tool_call(name: str, arguments: str) -> dict[str, object]:
    return {
        "index": 0,
        "id": "call_handbook",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _request() -> AgentRequest:
    return AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
        tools=ToolCatalog((_handbook_tool([]),)),
    )


def _handbook_tool(seen: list[str]) -> ToolDefinition[HandbookQuery]:
    def execute(arguments: HandbookQuery) -> str:
        seen.append(arguments.topic)
        if arguments.topic != "advising":
            return f"error: no handbook entry for {arguments.topic}"
        fact = "Advisors meet on Tuesdays."
        return f"source: handbook-advising; fact: {fact}"

    return ToolDefinition(
        name="retrieve_handbook",
        description="Look up one bounded handbook fact by topic.",
        arguments_model=HandbookQuery,
        execute=execute,
    )


class _BarrierStream(httpx2.SyncByteStream):
    """One answer chunk, then a parked handbook call."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.closed = False
        self.read_tool_chunk = False

    @override
    def __iter__(self) -> Iterator[bytes]:
        yield _chunk({"content": "Hel"})
        if not self.release.wait(timeout=5):
            raise TimeoutError("the consumer read the queued tool before closing")
        self.read_tool_chunk = True
        yield _chunk(
            {
                "tool_calls": [
                    _tool_call("retrieve_handbook", json.dumps({"topic": "advising"}))
                ]
            },
            finish_reason="tool_calls",
        )
        yield _DONE

    @override
    def close(self) -> None:
        self.closed = True
        self.release.set()


class _FailingCloseStream(httpx2.SyncByteStream):
    """One answer chunk, then a close failure."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.chunks_read = 0
        self.error = error if error is not None else ConnectionError("cleanup failed")

    @override
    def __iter__(self) -> Iterator[bytes]:
        self.chunks_read += 1
        yield _chunk({"content": "Hel"})
        self.chunks_read += 1
        yield _chunk(
            {
                "tool_calls": [
                    _tool_call("retrieve_handbook", json.dumps({"topic": "advising"}))
                ]
            },
            finish_reason="tool_calls",
        )
        yield _DONE

    @override
    def close(self) -> None:
        raise self.error


def _client(
    factories: list[Callable[[], httpx2.SyncByteStream]],
) -> OpenAI:
    def respond(_request: httpx2.Request) -> httpx2.Response:
        if not factories:
            raise AssertionError("unexpected provider request")
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=factories.pop(0)(),
        )

    return OpenAI(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(respond)),
    )


def advise(
    client: OpenAI, factories: list[Callable[[], httpx2.SyncByteStream]]
) -> None:
    """Run one handbook lookup and print the events the caller sees."""
    seen: list[str] = []
    factories.append(
        lambda: httpx2.ByteStream(
            _body(
                _chunk(
                    {
                        "tool_calls": [
                            _tool_call(
                                "retrieve_handbook",
                                json.dumps({"topic": "advising"}),
                            )
                        ]
                    },
                    finish_reason="tool_calls",
                )
            )
        )
    )
    factories.append(
        lambda: httpx2.ByteStream(
            _body(
                _chunk(
                    {
                        "content": "source: handbook-advising; fact: Advisors meet on Tuesdays."
                    },
                    finish_reason="stop",
                )
            )
        )
    )
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
        tools=ToolCatalog((_handbook_tool(seen),)),
    )
    print("advise:")
    run = run_agent(client, request)
    with run:
        for event in run:
            if isinstance(event, AnswerDelta):
                print(f"  answer: {event.text}")
            else:
                output = getattr(event, "output", None)
                if isinstance(output, str):
                    print(f"  tool: {output}")
    print(f"  outcome: {run.outcome.status}")
    if seen != ["advising"]:
        raise AssertionError(seen)


def early_exit(
    client: OpenAI,
    factories: list[Callable[[], httpx2.SyncByteStream]],
    *,
    raise_handler: bool,
) -> None:
    """Stop during a parked stream and require the queued tool not to run."""
    seen: list[str] = []
    stream = _BarrierStream()
    factories.append(lambda: stream)
    factories.append(
        lambda: httpx2.ByteStream(
            _body(_chunk({"content": "Again"}, finish_reason="stop"))
        )
    )
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
        tools=ToolCatalog((_handbook_tool(seen),)),
    )
    cause = ValueError("handler cause")
    run = run_agent(client, request)
    try:
        with run:
            for _event in run:
                if raise_handler:
                    raise RuntimeError("handler failed") from cause
                break
    except RuntimeError as error:
        if not raise_handler:
            raise
        if error.__cause__ is not cause:
            raise AssertionError(error.__cause__) from error
        if run.outcome.status != "closed":
            raise AssertionError(run.outcome.status) from error
    else:
        if raise_handler:
            raise AssertionError("handler exception was lost")
        if run.outcome.status != "closed":
            raise AssertionError(run.outcome.status)
    if not stream.closed or stream.read_tool_chunk or seen:
        raise AssertionError((stream.closed, stream.read_tool_chunk, seen))
    with run_agent(
        client,
        AgentRequest(
            model="advisor-model",
            messages=[{"role": "user", "content": "Again?"}],
            application_id="university-advisor",
        ),
    ) as second:
        texts = [event.text for event in second if isinstance(event, AnswerDelta)]
    if texts != ["Again"]:
        raise AssertionError(texts)
    if client.is_closed():
        raise AssertionError("provider client was closed")


def cleanup_failure(
    client: OpenAI,
    factories: list[Callable[[], httpx2.SyncByteStream]],
) -> None:
    """Require a close failure to stay indeterminate without hiding the handler error."""
    seen: list[str] = []
    stream = _FailingCloseStream()
    factories.append(lambda: stream)
    cause = ValueError("handler cause")
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
        tools=ToolCatalog((_handbook_tool(seen),)),
    )
    run = run_agent(client, request)
    try:
        with run:
            next(run)
            raise RuntimeError("handler failed") from cause
    except RuntimeError as error:
        if error.__cause__ is not cause:
            raise AssertionError(error.__cause__) from error
        if error.__notes__ != ["agent run cleanup also failed: cleanup failed"]:
            raise AssertionError(error.__notes__) from error
    else:
        raise AssertionError("handler exception was lost")
    if run.outcome.status != "indeterminate" or not run.outcome.blocks_conflicting_work:
        raise AssertionError(run.outcome.status)
    if stream.chunks_read != 1 or seen:
        raise AssertionError((stream.chunks_read, seen))
    run.close()
    if run.outcome.status != "indeterminate":
        raise AssertionError(run.outcome.status)
    if client.is_closed():
        raise AssertionError("provider client was closed")


def repeated_close(
    client: OpenAI,
    factories: list[Callable[[], httpx2.SyncByteStream]],
) -> None:
    """Require a second close to leave a completed outcome alone."""
    factories.append(
        lambda: httpx2.ByteStream(
            _body(_chunk({"content": "Tuesday."}, finish_reason="stop"))
        )
    )
    with run_agent(client, _request()) as run:
        list(run)
    if run.outcome.status != "completed":
        raise AssertionError(run.outcome.status)
    run.close()
    run.close()
    if run.outcome.status != "completed" or run.outcome.blocks_conflicting_work:
        raise AssertionError(run.outcome.status)


def main() -> None:
    factories: list[Callable[[], httpx2.SyncByteStream]] = []
    client = _client(factories)
    try:
        advise(client, factories)
        early_exit(client, factories, raise_handler=False)
        print("break: closed before the queued tool")
        early_exit(client, factories, raise_handler=True)
        print("raise: handler exception kept")
        cleanup_failure(client, factories)
        print("cleanup: indeterminate, caller exception kept")
        repeated_close(client, factories)
        print("close: repeated close stayed completed")
    finally:
        client.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"consumer failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
