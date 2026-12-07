"""Caller-owned agent runs: catalogs, discovery, and run lifetime."""

import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, sleep
from types import FrameType
from typing import Final, override

import httpx2
import pytest
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, JsonValue, field_validator

from aashir.agent import (
    AgentEvent,
    AgentRequest,
    AgentRun,
    AnswerDelta,
    ProviderError,
    ToolCallReceived,
    ToolResult,
    TurnCompleted,
    run_agent,
)
from aashir.tools import ToolCatalog, ToolDefinition, UncertainToolEffect
from tests.embed_consumer import _BarrierStream, _FailingCloseStream
from tests.helpers import (
    make_openai_client,
    make_round_trip_client,
    sse_body,
    sse_chunk,
    tool_call,
)

_FACT_LIMIT: Final = 80
_ADVISING_FACT: Final = "Advisors meet on Tuesdays. " + ("extra " * 40)
_HANDBOOK: Final = {"advising": (_ADVISING_FACT, "handbook-advising")}


# The class name determines provider-visible $defs and $ref keys.
class HandbookQuery(BaseModel):
    """Arguments for the fixture handbook lookup."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    topic: str


# The class name determines provider-visible $defs and $ref keys.
class ScoreQuery(BaseModel):
    """Arguments for the fixture score tool."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    points: int


def _handbook_tool(
    seen: list[str],
) -> ToolDefinition[HandbookQuery]:
    def execute(arguments: HandbookQuery) -> str:
        seen.append(arguments.topic)
        entry = _HANDBOOK.get(arguments.topic)
        if entry is None:
            return f"error: no handbook entry for {arguments.topic}"
        fact, source_id = entry
        return f"source: {source_id}; fact: {fact[:_FACT_LIMIT]}"

    return ToolDefinition(
        name="retrieve_handbook",
        description="Look up one bounded handbook fact by topic.",
        arguments_model=HandbookQuery,
        execute=execute,
    )


def _score_tool(seen: list[int]) -> ToolDefinition[ScoreQuery]:
    def execute(arguments: ScoreQuery) -> str:
        seen.append(arguments.points)
        return f"source: exam-rubric; score: {arguments.points}"

    return ToolDefinition(
        name="calculate_score",
        description="Score one exam from its point total.",
        arguments_model=ScoreQuery,
        execute=execute,
    )


def _client(
    respond: httpx2.MockTransport,
) -> OpenAI:
    return OpenAI(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        max_retries=0,
        http_client=httpx2.Client(transport=respond),
    )


def _payloads(requests: list[httpx2.Request]) -> list[dict[str, JsonValue]]:
    return [json.loads(request.content) for request in requests]


def _tool_names(payload: dict[str, JsonValue]) -> list[JsonValue]:
    tools = payload.get("tools", [])
    assert isinstance(tools, list)
    names: list[JsonValue] = []
    for tool in tools:
        assert isinstance(tool, dict)
        function = tool["function"]
        assert isinstance(function, dict)
        names.append(function["name"])
    return names


def _paired(events: list[AgentEvent]) -> list[tuple[str, str]]:
    received = [event for event in events if isinstance(event, ToolCallReceived)]
    results = [event for event in events if isinstance(event, ToolResult)]
    assert [(event.call_id, event.name) for event in received] == [
        (event.call_id, event.name) for event in results
    ]
    return [(event.call_id, event.name) for event in results]


def test_advisor_and_exam_runs_advertise_only_their_own_tools() -> None:
    # Given: two caller-owned catalogs and prompts in one process.
    assert len(_ADVISING_FACT) > _FACT_LIMIT
    handbook_topics: list[str] = []
    scores: list[int] = []
    requests: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        payload = json.loads(request.content)
        messages = payload["messages"]
        if messages[-1]["role"] == "tool":
            body = sse_body(
                sse_chunk(
                    {"content": messages[-1]["content"]},
                    finish_reason="stop",
                )
            )
        else:
            names = _tool_names(payload)
            if names == ["retrieve_handbook"]:
                call = tool_call(
                    0,
                    "call_handbook",
                    "retrieve_handbook",
                    json.dumps({"topic": "advising"}),
                )
            elif names == ["calculate_score"]:
                call = tool_call(
                    0,
                    "call_score",
                    "calculate_score",
                    json.dumps({"points": 9}),
                )
            else:
                raise AssertionError(names)
            body = sse_body(
                sse_chunk({"tool_calls": [call]}, finish_reason="tool_calls")
            )
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body,
        )

    advisor_messages: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": "When do advisors meet?"}
    ]
    exam_messages: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": "Score this exam: 9 points."}
    ]
    client = _client(httpx2.MockTransport(respond))

    # When: each run uses its own model, prompt, and catalog.
    with client:
        with run_agent(
            client,
            AgentRequest(
                model="advisor-model",
                messages=advisor_messages,
                application_id="university-advisor",
                tools=ToolCatalog((_handbook_tool(handbook_topics),)),
            ),
        ) as advisor:
            advisor_events = list(advisor)
        with run_agent(
            client,
            AgentRequest(
                model="exam-model",
                messages=exam_messages,
                application_id="exam-assistant",
                tools=ToolCatalog((_score_tool(scores),)),
            ),
        ) as exam:
            exam_events = list(exam)

    # Then: each answer uses its own tool result, and neither catalog leaks.
    advisor_answer = next(
        event.text for event in advisor_events if isinstance(event, AnswerDelta)
    )
    exam_answer = next(
        event.text for event in exam_events if isinstance(event, AnswerDelta)
    )
    assert advisor_answer.startswith("source: handbook-advising; fact: ")
    assert _ADVISING_FACT[:_FACT_LIMIT] in advisor_answer
    assert _ADVISING_FACT not in advisor_answer
    assert exam_answer == "source: exam-rubric; score: 9"
    assert _paired(advisor_events) == [("call_handbook", "retrieve_handbook")]
    assert _paired(exam_events) == [("call_score", "calculate_score")]
    assert isinstance(advisor_events[-1], TurnCompleted)
    assert isinstance(exam_events[-1], TurnCompleted)
    assert advisor.outcome.status == "completed"
    assert exam.outcome.status == "completed"
    assert not advisor.outcome.blocks_conflicting_work
    payloads = _payloads(requests)
    assert _tool_names(payloads[0]) == ["retrieve_handbook"]
    assert _tool_names(payloads[2]) == ["calculate_score"]
    assert payloads[0]["model"] == "advisor-model"
    assert payloads[2]["model"] == "exam-model"
    assert payloads[0]["messages"] == advisor_messages
    assert payloads[2]["messages"] == exam_messages
    assert advisor_messages == [{"role": "user", "content": "When do advisors meet?"}]
    assert all(
        "read_file" not in json.dumps(payload["tools"])
        for payload in payloads
        if "tools" in payload
    )
    assert "application_id" not in json.dumps(payloads)
    assert handbook_topics == ["advising"]
    assert scores == [9]


def test_a_run_cannot_call_another_catalog_or_the_file_tools(tmp_path: Path) -> None:
    # Given: an exam catalog, and a model that asks for the advisor and file tools.
    handbook_topics: list[str] = []
    path = tmp_path / "notes.txt"
    arguments = [
        tool_call(
            0,
            "call_handbook",
            "retrieve_handbook",
            json.dumps({"topic": "advising"}),
        ),
        tool_call(
            1,
            "call_file",
            "read_file",
            json.dumps({"file_path": str(path)}),
        ),
    ]
    first_turn = sse_body(
        sse_chunk({"tool_calls": arguments}, finish_reason="tool_calls")
    )
    client, requests = make_round_trip_client(first_turn)
    request = AgentRequest(
        model="exam-model",
        messages=[{"role": "user", "content": "Score this exam: 9 points."}],
        application_id="exam-assistant",
        tools=ToolCatalog((_score_tool([]),)),
    )

    # When: the exam run handles that response.
    with client, run_agent(client, request) as run:
        events = list(run)

    # Then: both calls fail honestly and neither foreign tool runs.
    assert _paired(events) == [
        ("call_handbook", "retrieve_handbook"),
        ("call_file", "read_file"),
    ]
    assert [event.output for event in events if isinstance(event, ToolResult)] == [
        "error: unknown tool called",
        "error: unknown tool called",
    ]
    assert handbook_topics == []
    assert not path.exists()
    assert _tool_names(_payloads(requests)[0]) == ["calculate_score"]
    assert run.outcome.status == "completed"


def test_empty_catalog_reports_an_unknown_tool_call() -> None:
    # Given: a run whose catalog advertises no tools.
    first_turn = sse_body(
        sse_chunk(
            {
                "tool_calls": [
                    tool_call(
                        0,
                        "call_missing",
                        "retrieve_handbook",
                        json.dumps({"topic": "advising"}),
                    )
                ]
            },
            finish_reason="tool_calls",
        )
    )
    client, requests = make_round_trip_client(first_turn)
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
    )

    # When: the model calls a tool anyway.
    with client, run_agent(client, request) as run:
        events = list(run)

    # Then: the call is an error result, and the request advertised nothing.
    results = [event for event in events if isinstance(event, ToolResult)]
    assert results == [
        ToolResult(
            call_id="call_missing",
            name="retrieve_handbook",
            output="error: unknown tool called",
        )
    ]
    assert "tools" not in _payloads(requests)[0]
    assert run.outcome.status == "completed"


def test_explicit_tool_error_stays_a_tool_result() -> None:
    # Given: a handbook tool whose missing topic is a known error string.
    seen: list[str] = []
    first_turn = sse_body(
        sse_chunk(
            {
                "tool_calls": [
                    tool_call(
                        0,
                        "call_missing",
                        "retrieve_handbook",
                        json.dumps({"topic": "missing"}),
                    )
                ]
            },
            finish_reason="tool_calls",
        )
    )
    client, _requests = make_round_trip_client(first_turn)
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "Look up parking."}],
        application_id="university-advisor",
        tools=ToolCatalog((_handbook_tool(seen),)),
    )

    # When: the model requests that topic.
    with client, run_agent(client, request) as run:
        events = list(run)

    # Then: the executor ran and its error is the tool result.
    assert seen == ["missing"]
    results = [event for event in events if isinstance(event, ToolResult)]
    assert results == [
        ToolResult(
            call_id="call_missing",
            name="retrieve_handbook",
            output="error: no handbook entry for missing",
        )
    ]
    assert run.outcome.status == "completed"


def test_library_run_does_not_discover_workspace_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: canary instruction, credential, and config files in the working directory.
    monkeypatch.chdir(tmp_path)
    canaries = {
        tmp_path / ".env": "OPENAI_API_KEY=canary-secret\n",
        tmp_path / "AGENTS.md": "CANARY CODING INSTRUCTIONS\n",
        tmp_path / "config.toml": "model = 'canary-model'\n",
    }
    for path, text in canaries.items():
        path.write_text(text, encoding="utf-8")
    before = {path: path.read_bytes() for path in canaries}
    before_env = dict(os.environ)
    before_signal = signal.getsignal(signal.SIGINT)
    messages: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": "When do advisors meet?"}
    ]
    body = sse_body(sse_chunk({"content": "Tuesday."}, finish_reason="stop"))
    client, requests = make_round_trip_client(body)
    request = AgentRequest(
        model="advisor-model",
        messages=messages,
        application_id="university-advisor",
    )

    # When: a library run answers without a file catalog.
    with client, run_agent(client, request) as run:
        events = list(run)

    # Then: the provider sees only the caller's messages, and the process is unchanged.
    raw_request = requests[0].content.decode()
    assert _payloads(requests)[0]["messages"] == messages
    assert "CANARY CODING INSTRUCTIONS" not in raw_request
    assert "canary-secret" not in raw_request
    assert "canary-model" not in raw_request
    assert "application_id" not in raw_request
    assert messages == [{"role": "user", "content": "When do advisors meet?"}]
    assert {path: path.read_bytes() for path in canaries} == before
    assert {path.name for path in tmp_path.iterdir()} == {
        ".env",
        "AGENTS.md",
        "config.toml",
    }
    assert Path.cwd() == tmp_path
    assert dict(os.environ) == before_env
    assert signal.getsignal(signal.SIGINT) is before_signal
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert events[-1] == TurnCompleted(produced_answer=True)
    assert run.outcome.status == "completed"


def test_importing_the_library_leaves_canary_files_unchanged(tmp_path: Path) -> None:
    # Given: canary files in a temporary working directory.
    for name, text in (
        (".env", "OPENAI_API_KEY=canary-secret\n"),
        ("AGENTS.md", "CANARY CODING INSTRUCTIONS\n"),
        ("config.toml", "model = 'canary-model'\n"),
    ):
        (tmp_path / name).write_text(text, encoding="utf-8")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)

    # When: a fresh interpreter imports only the public packages.
    completed = subprocess.run(
        [sys.executable, "-c", "import aashir.agent, aashir.tools"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    # Then: import prints nothing and does not rewrite the directory.
    assert completed.returncode == 0
    assert completed.stdout == ""
    assert completed.stderr == ""
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_agent_request_rejects_an_empty_application_id() -> None:
    # Given: a request with no application id.
    # When: the caller builds it.
    with pytest.raises(ValueError, match="application_id") as error:
        AgentRequest(
            model="advisor-model",
            messages=[],
            application_id="",
        )

    # Then: the request is refused.
    assert str(error.value) == "application_id must be a non-empty string"


def test_agent_request_keeps_the_positional_tool_catalog() -> None:
    # Given: a caller's selected catalog.
    catalog = ToolCatalog((_handbook_tool([]),))

    # When: the caller uses the existing positional constructor.
    request = AgentRequest("advisor-model", [], catalog)

    # Then: the run still receives those tools.
    assert request.tools is catalog
    assert request.application_id is None


def test_break_closes_a_held_stream_without_dispatching_the_queued_tool() -> None:
    # Given: a stream parked before a handbook call, and one shared client.
    stream = _BarrierStream()
    seen: list[str] = []
    received: list[AgentEvent] = []
    client = make_openai_client(stream)
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
        tools=ToolCatalog((_handbook_tool(seen),)),
    )

    # When: the caller stops after the first answer fragment.
    with client:
        with run_agent(client, request) as run:
            for event in run:
                received.append(event)
                break
        client_stayed_open = not client.is_closed()

    # Then: the run closes its response before dispatch and the client stays open.
    assert received == [AnswerDelta("Hel")]
    assert stream.closed
    assert not stream.read_tool_chunk
    assert run.outcome.status == "closed"
    assert run.outcome.produced_answer
    assert seen == []
    assert not run.outcome.blocks_conflicting_work
    assert client_stayed_open


def test_consumer_exception_closes_the_stream_and_keeps_its_cause() -> None:
    # Given: a held stream and a handler failure that already has a cause.
    stream = _BarrierStream()
    seen: list[str] = []
    cause = ValueError("handler cause")

    def respond(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
        )

    client = _client(httpx2.MockTransport(respond))
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
        tools=ToolCatalog((_handbook_tool(seen),)),
    )

    # When: the handler raises after the first event.
    with (
        client,
        pytest.raises(RuntimeError, match="handler failed") as error,
        run_agent(client, request) as run,
    ):
        next(run)
        raise RuntimeError("handler failed") from cause

    # Then: the caller's exception and cause survive, and the tool was not dispatched.
    assert error.value.__cause__ is cause
    assert stream.closed
    assert not stream.read_tool_chunk
    assert seen == []
    assert run.outcome.status == "closed"


@pytest.mark.parametrize(("cleanup",), [(ConnectionError,), (KeyboardInterrupt,)])
def test_cleanup_failure_is_indeterminate_and_preserves_the_caller_exception(
    cleanup: type[BaseException],
) -> None:
    # Given: a response whose close fails, and a handler exception with a cause.
    cleanup_error = cleanup("cleanup failed")
    stream = _FailingCloseStream(cleanup_error)
    seen: list[str] = []
    cause = ValueError("handler cause")

    def respond(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
        )

    client = _client(httpx2.MockTransport(respond))
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
        tools=ToolCatalog((_handbook_tool(seen),)),
    )

    # When: the handler raises while that response is still open.
    with (
        client,
        pytest.raises(RuntimeError, match="handler failed") as error,
        run_agent(client, request) as run,
    ):
        next(run)
        raise RuntimeError("handler failed") from cause

    # Then: the caller exception keeps its cause, and the outcome is not success.
    assert error.value.__cause__ is cause
    assert error.value.__notes__ == ["agent run cleanup also failed: cleanup failed"]
    assert stream.chunks_read == 1
    assert seen == []
    assert run.outcome.status == "indeterminate"
    assert run.outcome.blocks_conflicting_work
    assert run.outcome.error is cleanup_error


def test_cleanup_failure_on_stream_exhaustion_is_indeterminate() -> None:
    # Given: a response whose close fails after the final chunk.
    cleanup_error = ConnectionError("cleanup failed")
    client = make_openai_client(_FailingCloseStream(cleanup_error))
    request = AgentRequest("advisor-model", [])

    # When: the caller drains the stream.
    with (
        client,
        pytest.raises(ConnectionError, match="cleanup failed") as raised,
        run_agent(client, request) as run,
    ):
        list(run)

    # Then: the cleanup error survives and conflicts stay blocked.
    assert raised.value is cleanup_error
    assert run.outcome.error is cleanup_error
    assert run.outcome.blocks_conflicting_work


def test_cleanup_failure_preserves_a_caller_error_with_frozen_fields() -> None:
    # Given: a failing stream and a caller exception with frozen fields.
    client = make_openai_client(_FailingCloseStream())
    request = AgentRequest("advisor-model", [])
    caller_error = ProviderError(category="protocol", message="handler failed")
    cause = ValueError("handler cause")

    # When: that exception is raised while the stream is open.
    with (
        client,
        pytest.raises(ProviderError) as raised,
        run_agent(client, request) as run,
    ):
        next(run)
        raise caller_error from cause

    # Then: the caller exception and its cause survive the cleanup failure.
    assert raised.value is caller_error
    assert raised.value.__cause__ is cause
    assert run.outcome.blocks_conflicting_work


def test_cleanup_failure_without_a_caller_exception_is_not_success() -> None:
    # Given: a response whose close fails.
    stream = _FailingCloseStream()

    def respond(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
        )

    client = _client(httpx2.MockTransport(respond))
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
    )

    # When: the caller stops after the first event.
    with (
        client,
        pytest.raises(ConnectionError, match="cleanup failed"),
        run_agent(client, request) as run,
    ):
        next(run)

    # Then: close reports an unresolved effect.
    assert run.outcome.status == "indeterminate"
    assert run.outcome.blocks_conflicting_work


def test_close_before_iteration_makes_no_provider_request() -> None:
    # Given: a client that records every request.
    requests: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(500)

    client = _client(httpx2.MockTransport(respond))
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
    )

    # When: the caller closes the run before reading an event.
    with client, run_agent(client, request) as run:
        pass

    # Then: no request was sent, and the outcome is closed rather than completed.
    assert requests == []
    assert run.outcome.status == "closed"
    assert not run.outcome.produced_answer


def test_repeated_close_after_completion_keeps_the_outcome() -> None:
    # Given: a finished answer stream.
    body = sse_body(sse_chunk({"content": "Tuesday."}, finish_reason="stop"))
    client = make_openai_client(httpx2.ByteStream(body))
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
    )

    with client, run_agent(client, request) as run:
        events = list(run)

    # When: the caller closes the completed run again.
    run.close()

    # Then: the recorded outcome stays completed.
    assert events[-1] == TurnCompleted(produced_answer=True)
    assert run.outcome.status == "completed"
    assert run.outcome.produced_answer


def test_cancel_stops_before_a_queued_tool() -> None:
    # Given: an answer fragment followed by a handbook call.
    seen: list[str] = []
    body = sse_body(
        sse_chunk({"content": "Hel"}),
        sse_chunk(
            {
                "tool_calls": [
                    tool_call(
                        0,
                        "call_queued",
                        "retrieve_handbook",
                        json.dumps({"topic": "advising"}),
                    )
                ]
            },
            finish_reason="tool_calls",
        ),
    )
    client = make_openai_client(httpx2.ByteStream(body))
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
        tools=ToolCatalog((_handbook_tool(seen),)),
    )

    # When: the caller cancels after the first fragment.
    with client, run_agent(client, request) as run:
        first = next(run)
        run.cancel()
        rest = list(run)

    # Then: iteration stops and the handbook tool does not run.
    assert isinstance(first, AnswerDelta)
    assert rest == []
    assert seen == []
    assert run.outcome.status == "cancelled"
    assert run.outcome.produced_answer
    assert not run.outcome.blocks_conflicting_work


def test_uncertain_tool_effect_blocks_conflicting_work() -> None:
    # Given: a handbook tool that raises after it starts.

    def execute(_arguments: HandbookQuery) -> str:
        raise RuntimeError("secret token")

    tool = ToolDefinition(
        name="retrieve_handbook",
        description="Look up one bounded handbook fact by topic.",
        arguments_model=HandbookQuery,
        execute=execute,
    )
    first_turn = sse_body(
        sse_chunk(
            {
                "tool_calls": [
                    tool_call(
                        0,
                        "call_handbook",
                        "retrieve_handbook",
                        json.dumps({"topic": "advising"}),
                    )
                ]
            },
            finish_reason="tool_calls",
        )
    )
    client, _requests = make_round_trip_client(first_turn)
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
        tools=ToolCatalog((tool,)),
    )

    # When: the run executes that call.
    with (
        client,
        pytest.raises(UncertainToolEffect) as error,
        run_agent(client, request) as run,
    ):
        list(run)

    # Then: the outcome stays indeterminate and does not reveal the exception text.
    assert run.outcome.status == "indeterminate"
    assert run.outcome.blocks_conflicting_work
    assert run.outcome.error is error.value
    assert "secret token" not in str(error.value)
    assert isinstance(error.value.__cause__, RuntimeError)


def test_provider_failure_records_a_failed_outcome() -> None:
    # Given: a provider stream that fails before a turn completes.
    body = sse_body(sse_chunk({"content": "Partial"}, finish_reason="length"))
    client = make_openai_client(httpx2.ByteStream(body))
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
    )

    # When: the caller drains the run.
    with (
        client,
        pytest.raises(ProviderError) as error,
        run_agent(client, request) as run,
    ):
        list(run)

    # Then: the outcome is the known failure, not success or an unknown effect.
    assert error.value.category == "context_length"
    assert run.outcome.status == "failed"
    assert run.outcome.error is error.value
    assert run.outcome.produced_answer
    assert not run.outcome.blocks_conflicting_work


def test_interrupted_tool_blocks_conflicting_work() -> None:
    # Given: a selected tool that mutates state before it is interrupted.
    effects: list[str] = []
    interrupt = KeyboardInterrupt()

    def execute(arguments: HandbookQuery) -> str:
        effects.append(arguments.topic)
        raise interrupt

    tool = ToolDefinition(
        name="retrieve_handbook",
        description="Look up one handbook fact.",
        arguments_model=HandbookQuery,
        execute=execute,
    )
    call = tool_call(0, "call_handbook", tool.name, '{"topic":"advising"}')
    body = sse_body(sse_chunk({"tool_calls": [call]}, finish_reason="tool_calls"))
    client = make_openai_client(httpx2.ByteStream(body))
    request = AgentRequest("advisor-model", [], ToolCatalog((tool,)))

    # When: the caller iterates the run.
    with (
        client,
        pytest.raises(KeyboardInterrupt) as raised,
        run_agent(client, request) as run,
    ):
        list(run)

    # Then: the original interrupt survives and the effect remains uncertain.
    assert effects == ["advising"]
    assert raised.value is interrupt
    assert run.outcome.error is interrupt
    assert run.outcome.blocks_conflicting_work


@pytest.mark.parametrize(
    ("operation", "status"), [("cancel", "cancelled"), ("close", "closed")]
)
def test_stop_during_validation_stops_the_unstarted_tool(
    operation: str,
    status: str,
) -> None:
    # Given: tool arguments whose validator pauses before admitting execution.
    validating = threading.Event()
    release = threading.Event()
    effects: list[str] = []

    # The class name determines provider-visible $defs and $ref keys.
    class PausedQuery(HandbookQuery):
        @field_validator("topic")
        @classmethod
        def pause_validation(cls, topic: str) -> str:
            validating.set()
            if not release.wait(timeout=5):
                raise TimeoutError("the test did not release validation")
            return topic

    def execute(arguments: PausedQuery) -> str:
        effects.append(arguments.topic)
        return "done"

    tool = ToolDefinition("retrieve_handbook", "Look up a fact.", PausedQuery, execute)
    call = tool_call(0, "call_handbook", tool.name, '{"topic":"advising"}')
    body = sse_body(sse_chunk({"tool_calls": [call]}, finish_reason="tool_calls"))
    client = make_openai_client(httpx2.ByteStream(body))
    request = AgentRequest("advisor-model", [], ToolCatalog((tool,)))

    with client, run_agent(client, request) as run, ThreadPoolExecutor(2) as workers:
        next(run)
        iteration = workers.submit(next, run, None)
        try:
            assert validating.wait(timeout=5)

            # When: the caller stops the run during validation.
            closer = None
            if operation == "cancel":
                run.cancel()
            else:
                closer = workers.submit(run.close)
                _wait_until_closing(run)
        finally:
            release.set()
        result = iteration.result(timeout=5)
        if closer is not None:
            closer.result(timeout=5)

    # Then: the executor never starts and the run records the selected stop.
    assert effects == []
    assert result is None
    assert run.outcome.status == status


def _wait_until_closing(run: AgentRun) -> None:
    """Wait for close to reject new iteration while a worker owns the run."""
    deadline = monotonic() + 4
    while monotonic() < deadline:
        try:
            next(run)
        except StopIteration:
            return
        except ValueError:
            sleep(0.001)
    raise TimeoutError("close did not stop further iteration")


def test_close_from_another_thread_waits_for_the_running_tool() -> None:
    # Given: a handbook tool that blocks until this test releases it.
    started = threading.Event()
    release = threading.Event()

    def execute(_arguments: HandbookQuery) -> str:
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("the test did not release the tool")
        return "done"

    tool = ToolDefinition(
        name="retrieve_handbook",
        description="Look up one bounded handbook fact by topic.",
        arguments_model=HandbookQuery,
        execute=execute,
    )
    first_turn = sse_body(
        sse_chunk(
            {
                "tool_calls": [
                    tool_call(
                        0,
                        "call_handbook",
                        "retrieve_handbook",
                        json.dumps({"topic": "advising"}),
                    )
                ]
            },
            finish_reason="tool_calls",
        )
    )
    client, _requests = make_round_trip_client(first_turn)
    request = AgentRequest(
        model="advisor-model",
        messages=[{"role": "user", "content": "When do advisors meet?"}],
        application_id="university-advisor",
        tools=ToolCatalog((tool,)),
    )

    with client, run_agent(client, request) as run, ThreadPoolExecutor(2) as workers:
        announced = next(run)
        iteration = workers.submit(next, run)
        try:
            assert started.wait(timeout=5)

            # When: another thread closes the run while the tool is running.
            closer = workers.submit(run.close)
            _wait_until_closing(run)
            close_waited = not closer.done()
        finally:
            release.set()
        result = iteration.result(timeout=5)
        closer.result(timeout=5)

    # Then: close did not return before the tool finished.
    assert close_waited
    assert isinstance(announced, ToolCallReceived)
    assert result == ToolResult(
        call_id="call_handbook",
        name="retrieve_handbook",
        output="done",
    )
    assert run.outcome.status == "closed"


@pytest.mark.skipif(sys.platform == "win32", reason="needs a thread-directed SIGINT")
def test_interrupted_close_waits_for_the_running_tool() -> None:
    # Given: a synchronous tool parked before its mutation completes.
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    interrupt_seen = threading.Event()
    main_thread = threading.get_ident()

    def execute(_arguments: HandbookQuery) -> str:
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("the test did not release the tool")
        finished.set()
        return "done"

    tool = ToolDefinition(
        "retrieve_handbook", "Look up a fact.", HandbookQuery, execute
    )
    call = tool_call(0, "call_handbook", tool.name, '{"topic":"advising"}')
    body = sse_body(sse_chunk({"tool_calls": [call]}, finish_reason="tool_calls"))
    client = make_openai_client(httpx2.ByteStream(body))
    request = AgentRequest("advisor-model", [], ToolCatalog((tool,)))

    def receive_interrupt(_signal: int, _frame: FrameType | None) -> None:
        interrupt_seen.set()
        raise KeyboardInterrupt

    def interrupt_close(run: AgentRun) -> None:
        _wait_until_closing(run)
        signal.pthread_kill(main_thread, signal.SIGINT)
        if not interrupt_seen.wait(timeout=5):
            raise TimeoutError("close did not receive SIGINT")
        release.set()

    with client, run_agent(client, request) as run, ThreadPoolExecutor(2) as workers:
        next(run)
        iteration = workers.submit(next, run)
        previous_handler = signal.signal(signal.SIGINT, receive_interrupt)
        try:
            assert started.wait(timeout=5)
            sender = workers.submit(interrupt_close, run)

            # When: SIGINT arrives while close is waiting for the active tool.
            with pytest.raises(KeyboardInterrupt):
                run.close()
            finished_before_interrupt_returned = finished.is_set()
            outcome = run.outcome
            sender.result(timeout=5)
        finally:
            release.set()
            signal.signal(signal.SIGINT, previous_handler)
        iteration.result(timeout=5)

    # Then: close restores the interrupt only after the known tool outcome.
    assert finished_before_interrupt_returned
    assert outcome.status == "closed"


@pytest.mark.parametrize(("late_read_error",), [(False,), (True,)])
def test_close_finishes_even_if_the_transport_read_stays_blocked(
    late_read_error: bool,
) -> None:
    # Given: a response whose transport close cannot release a blocked read.
    reading = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    class BlockedResponse(httpx2.SyncByteStream):
        @override
        def __iter__(self) -> Iterator[bytes]:
            yield sse_chunk({"content": "Partial"})
            reading.set()
            if not release.wait(timeout=5):
                raise TimeoutError("the test did not release the read")
            if late_read_error:
                raise httpx2.ReadError("provider read failed")
            yield sse_body(sse_chunk({"content": "Late"}, finish_reason="stop"))

        @override
        def close(self) -> None:
            closed.set()

    client = make_openai_client(BlockedResponse())
    request = AgentRequest("advisor-model", [])

    # When: another thread closes the run during that read.
    with client, run_agent(client, request) as run, ThreadPoolExecutor(2) as workers:
        iteration = workers.submit(list, run)
        try:
            assert reading.wait(timeout=5)
            workers.submit(run.close).result(timeout=2)
            closed_while_reading = closed.is_set() and not iteration.done()
        finally:
            release.set()
        read_error = iteration.exception(timeout=5)

    # Then: close releases the response, and a late read delivers no new events.
    assert closed_while_reading
    assert run.outcome.status == "closed"
    assert not run.outcome.blocks_conflicting_work
    if late_read_error:
        assert isinstance(read_error, ProviderError)
        assert read_error.category == "provider_unavailable"
    else:
        assert iteration.result() == [AnswerDelta("Partial")]


def test_outcome_is_unavailable_before_close() -> None:
    # Given: a run that has not been entered.
    client = make_openai_client(
        httpx2.ByteStream(
            sse_body(sse_chunk({"content": "Tuesday."}, finish_reason="stop"))
        )
    )
    run = run_agent(
        client,
        AgentRequest(
            model="advisor-model",
            messages=[{"role": "user", "content": "When do advisors meet?"}],
            application_id="university-advisor",
        ),
    )

    # When: the caller reads the outcome before closing.
    with client, run, pytest.raises(RuntimeError, match="after close") as raised:
        _ = run.outcome

    # Then: the error identifies when the outcome becomes available.
    assert str(raised.value) == "agent run outcome is available after close"
    client.close()
