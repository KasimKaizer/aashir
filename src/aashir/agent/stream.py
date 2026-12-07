"""Provider stream parsing and event conversion."""

import threading
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from typing import override

from httpx2 import Response, SyncByteStream
from openai import OpenAI, Stream, omit
from openai.types.chat import ChatCompletionChunk, ChatCompletionMessageParam
from openai.types.chat.chat_completion_chunk import ChoiceDelta

from aashir.agent.contracts import (
    AgentEvent,
    AgentRequest,
    AnswerDelta,
    ReasoningDelta,
    ReasoningSummary,
)
from aashir.agent.tool_calls import _ToolCallAccumulator


@dataclass(frozen=True, slots=True)
class _StreamedCompletion:
    """Assembled content, finish reason, and tool calls from one response."""

    content: str | None
    finish_reason: str | None
    tool_calls: tuple[_ToolCallAccumulator, ...]


class _ResponseBody(SyncByteStream):
    """Coordinate SDK and run cleanup of one synchronous response body."""

    def __init__(self, response: Response) -> None:
        body = response.stream
        assert isinstance(body, SyncByteStream)
        self._body = body
        self._close_lock = threading.Lock()
        self._closed = threading.Event()
        if response.is_closed:
            self._closed.set()
        self._close_error: BaseException | None = None
        response.stream = self

    @override
    def __iter__(self) -> Iterator[bytes]:
        body = iter(self._body)
        while not self._closed.is_set():
            chunk = next(body, None)
            if chunk is None or self._closed.is_set():
                return
            yield chunk

    @override
    def close(self) -> None:
        with self._close_lock:
            if self._closed.is_set():
                return
            self._closed.set()
            try:
                self._body.close()
            except BaseException as error:
                # The SDK closes from a finally block. Report cleanup at the run
                # boundary so it cannot replace a provider or caller exception.
                self._close_error = error

    @property
    def close_error(self) -> BaseException | None:
        """Wait for any concurrent close and return its recorded failure."""
        with self._close_lock:
            return self._close_error


def _events_from_delta(delta: ChoiceDelta) -> Iterator[AgentEvent]:
    """Convert one provider delta into events, ignoring unknown reasoning types.

    Args:
        delta: One streamed provider delta.

    Yields:
        Answer and reasoning events represented by the delta.
    """
    if delta.content:
        yield AnswerDelta(text=delta.content)

    if not delta.model_extra:
        return

    # Prefer `reasoning`, then `reasoning_content`; details text is fallback only.
    # Summary details remain independent of this raw-reasoning choice.
    reasoning = delta.model_extra.get("reasoning")
    has_raw_reasoning: bool = False
    if not isinstance(reasoning, str) or not reasoning:
        reasoning = delta.model_extra.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        has_raw_reasoning = True
        yield ReasoningDelta(text=reasoning)

    reasoning_details = delta.model_extra.get("reasoning_details")
    if not isinstance(reasoning_details, list):
        return

    for reasoning_detail in reasoning_details:
        if not isinstance(reasoning_detail, dict):
            continue

        match reasoning_detail:
            case {"type": "reasoning.text", "text": str() as text}:
                if not has_raw_reasoning:
                    yield ReasoningDelta(text=text)
            case {"type": "reasoning.summary", "summary": str() as summary}:
                yield ReasoningSummary(text=summary)
            case _:
                continue


def _open_completion(
    client: OpenAI,
    request: AgentRequest,
    history: list[ChatCompletionMessageParam],
) -> Stream[ChatCompletionChunk]:
    """Open the response for one model round."""
    return client.chat.completions.create(
        model=request.model,
        messages=history,
        stream=True,
        reasoning_effort=(
            request.reasoning_effort if request.reasoning_effort is not None else omit
        ),
        # The API rejects an empty tools list, so an empty catalog is left out.
        tools=request.tools.provider_tools() or omit,
    )


def _stream_completion(
    stream: Stream[ChatCompletionChunk],
) -> Generator[AgentEvent, None, _StreamedCompletion | None]:
    """Yield events live, then assemble the completion for the agent loop.

    Args:
        stream: Open provider response owned by the agent run.

    Yields:
        Answer, reasoning, and tool-related events from provider chunks.

    Returns:
        The assembled completion, or None if the provider sent no choices.
    """

    tool_calls: dict[int, _ToolCallAccumulator] = {}
    answer_parts: list[str] = []
    has_choice = False
    finish_reason: str | None = None

    for event in stream:
        if not event.choices:
            continue

        has_choice = True
        choice = event.choices[0]
        if choice.finish_reason is not None:
            finish_reason = choice.finish_reason
        delta = choice.delta
        if delta.content:
            answer_parts.append(delta.content)
        yield from _events_from_delta(delta)

        for tool_call_delta in delta.tool_calls or []:
            accumulator = tool_calls.setdefault(
                tool_call_delta.index, _ToolCallAccumulator()
            )
            if tool_call_delta.id and not accumulator.call_id:
                accumulator.call_id = tool_call_delta.id
            if tool_call_delta.function:
                if tool_call_delta.function.name and not accumulator.name:
                    accumulator.name = tool_call_delta.function.name
                if tool_call_delta.function.arguments:
                    accumulator.arguments += tool_call_delta.function.arguments

    if not has_choice:
        return None

    return _StreamedCompletion(
        content="".join(answer_parts) or None,
        finish_reason=finish_reason,
        tool_calls=tuple(tool_calls[index] for index in sorted(tool_calls)),
    )
