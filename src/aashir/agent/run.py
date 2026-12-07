"""One closeable agent run over the shared provider loop."""

import json
import threading
from collections.abc import Callable, Generator
from contextlib import suppress
from types import TracebackType
from typing import Self

from openai import APIError, OpenAI
from openai.types.chat import ChatCompletionMessageParam

from aashir.agent.contracts import (
    AgentEvent,
    AgentRequest,
    AgentRunOutcome,
    AgentRunStatus,
    AnswerDelta,
    TurnCompleted,
)
from aashir.agent.provider_errors import ProviderError, _normalize_provider_error
from aashir.agent.stream import (
    _open_completion,
    _ResponseBody,
    _stream_completion,
    _StreamedCompletion,
)
from aashir.agent.tool_calls import _execute_tool_calls
from aashir.tools.errors import UncertainToolEffect


class AgentRun:
    """One agent run, closed when its scope exits."""

    __slots__ = (
        "_cancel_requested",
        "_cleanup_error",
        "_client",
        "_close_thread",
        "_closing",
        "_completed",
        "_condition",
        "_failure",
        "_iteration_thread",
        "_iterator",
        "_outcome",
        "_produced_answer",
        "_request",
        "_response",
    )

    def __init__(self, client: OpenAI, request: AgentRequest) -> None:
        self._client = client
        self._request = request
        self._iterator = self._iterate()
        self._closing = False
        self._cancel_requested = False
        self._completed = False
        self._condition = threading.Condition()
        self._close_thread: threading.Thread | None = None
        self._iteration_thread: threading.Thread | None = None
        self._response: _ResponseBody | None = None
        self._cleanup_error: BaseException | None = None
        self._failure: BaseException | None = None
        self._produced_answer = False
        self._outcome: AgentRunOutcome | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        """Close the run and preserve a caller exception over a cleanup failure."""
        try:
            self.close()
        except BaseException as cleanup_error:
            if exc is None:
                raise
            if exc is not cleanup_error:
                # Some caller exceptions reject notes, including frozen dataclasses.
                # The outcome retains the cleanup error in either case.
                with suppress(Exception):
                    BaseException.add_note(
                        exc, f"agent run cleanup also failed: {cleanup_error}"
                    )
        return False

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> AgentEvent:
        with self._condition:
            if self._closing or self._cancel_requested or self._failure is not None:
                raise StopIteration
            if self._iteration_thread is not None:
                raise ValueError("agent run is already being iterated")
            self._iteration_thread = threading.current_thread()
        event: AgentEvent | None = None
        try:
            event = next(self._iterator)
        except StopIteration:
            raise
        except BaseException as error:
            with self._condition:
                self._failure = error
            raise
        finally:
            with self._condition:
                closed_during_read = self._outcome is not None
                if (
                    not closed_during_read
                    and isinstance(event, AnswerDelta)
                    and event.text
                ):
                    self._produced_answer = True
                self._iteration_thread = None
                self._condition.notify_all()
        if closed_during_read:
            self._iterator.close()
            raise StopIteration
        return event

    @property
    def outcome(self) -> AgentRunOutcome:
        """Return the outcome recorded by ``close``.

        Raises:
            RuntimeError: If the run has not been closed.
        """
        with self._condition:
            if self._outcome is None:
                raise RuntimeError("agent run outcome is available after close")
            return self._outcome

    def cancel(self) -> None:
        """Ask the run to stop before the next model round or tool call.

        A tool that has already started still finishes. ``close`` performs
        the cleanup.
        """
        with self._condition:
            self._cancel_requested = True

    def close(self) -> None:
        """Stop unstarted work, close this run's response stream, and record the outcome.

        A second call does nothing. The supplied provider client stays open.
        A tool already running on the iterating thread is not abandoned: close
        from another thread waits until that thread leaves the current event.
        Close releases an active provider response. A read already in progress
        finishes on its own thread and still reports any provider error there.

        Raises:
            RuntimeError: If invoked from inside the run's active iteration.
            KeyboardInterrupt: If interrupted while waiting for a tool, after
                that tool finishes.
            BaseException: If closing the response stream fails. The outcome
                records the cleanup failure as ``indeterminate``.
        """
        caller = threading.current_thread()
        owns_close = False
        try:
            with self._condition:
                if self._iteration_thread is caller:
                    raise RuntimeError(
                        "cannot close an agent run during its own iteration"
                    )
                if self._close_thread is caller:
                    return
                interruption = self._wait_for_close(lambda: self._close_thread is None)
                if self._outcome is not None:
                    if interruption is not None:
                        raise interruption
                    return
                owns_close = True
                self._close_thread = caller
                self._closing = True
                waiting_interrupt = self._wait_for_close(
                    lambda: self._response is not None or self._iteration_thread is None
                )
                interruption = interruption or waiting_interrupt
                response = self._response
            if response is not None:
                response.close()
                self._cleanup_error = response.close_error
            with self._condition:
                reader_active = self._iteration_thread is not None
                if reader_active:
                    # Some transports leave the read blocked until its timeout.
                    # The reader disposes the generator when that read returns.
                    self._outcome = self._final_outcome()
            if not reader_active:
                try:
                    self._iterator.close()
                except BaseException as error:
                    self._cleanup_error = error
                with self._condition:
                    self._outcome = self._final_outcome()
        finally:
            if owns_close:
                with self._condition:
                    self._close_thread = None
                    self._condition.notify_all()
        if interruption is not None:
            raise interruption
        if self._cleanup_error is not None:
            raise self._cleanup_error

    def _wait_for_close(self, ready: Callable[[], bool]) -> KeyboardInterrupt | None:
        """Wait under the condition lock and defer SIGINT until cleanup is safe."""
        interruption: KeyboardInterrupt | None = None
        while not ready():
            try:
                self._condition.wait()
            except KeyboardInterrupt as error:
                interruption = interruption or error
        return interruption

    def _final_outcome(self) -> AgentRunOutcome:
        failure = self._failure
        if self._cleanup_error is not None:
            return AgentRunOutcome(
                "indeterminate", self._produced_answer, self._cleanup_error
            )
        if failure is not None:
            if isinstance(failure, Exception) and not isinstance(
                failure, UncertainToolEffect
            ):
                return AgentRunOutcome("failed", self._produced_answer, failure)
            return AgentRunOutcome("indeterminate", self._produced_answer, failure)
        if self._completed:
            status: AgentRunStatus = "completed"
        elif self._cancel_requested:
            status = "cancelled"
        else:
            status = "closed"
        return AgentRunOutcome(status, self._produced_answer)

    def _should_stop(self) -> bool:
        with self._condition:
            return self._closing or self._cancel_requested

    def _model_round(
        self, history: list[ChatCompletionMessageParam]
    ) -> Generator[AgentEvent, None, _StreamedCompletion | None]:
        """Publish the owned response so close can release a blocked reader."""
        stream = _open_completion(self._client, self._request, history)
        response = _ResponseBody(stream.response)
        try:
            with self._condition:
                self._response = response
                self._condition.notify_all()
            if self._should_stop():
                return None
            return (yield from _stream_completion(stream))
        finally:
            stream.close()
            self._cleanup_error = response.close_error
            with self._condition:
                self._response = None

    def _iterate(self) -> Generator[AgentEvent]:
        """Yield events for each model round and the tools selected on the request."""
        history: list[ChatCompletionMessageParam] = list(self._request.messages)
        while not self._should_stop():
            try:
                completion = yield from self._model_round(history)
            except APIError as error:
                raise _normalize_provider_error(error) from error
            except json.JSONDecodeError as error:
                raise ProviderError(
                    category="protocol",
                    message="provider stream contained an event that is not JSON",
                ) from error
            if self._should_stop():
                return
            if self._cleanup_error is not None:
                raise self._cleanup_error
            if completion is None:
                raise ProviderError(
                    category="protocol",
                    message="provider stream contained no completion choices",
                )

            # Provider finish reasons are open-ended, so unknown values get normalized.
            match completion.finish_reason:
                case "stop":
                    if completion.tool_calls:
                        raise ProviderError(
                            category="protocol",
                            message="stop completion contained tool calls",
                        )
                    self._completed = True
                    yield TurnCompleted(produced_answer=self._produced_answer)
                    return
                case "tool_calls":
                    if not completion.tool_calls:
                        raise ProviderError(
                            category="protocol",
                            message="tool_calls completion contained no tool calls",
                        )
                case "length":
                    raise ProviderError(
                        category="context_length",
                        message="completion was truncated at the model's token limit",
                    )
                case "content_filter":
                    raise ProviderError(
                        category="content_policy",
                        message="completion was blocked by the provider's content filter",
                    )
                case "function_call" | None:
                    raise ProviderError(
                        category="protocol",
                        message=(
                            "completion did not finish successfully: "
                            f"{completion.finish_reason!r}"
                        ),
                    )
                case unknown_finish_reason:
                    raise ProviderError(
                        category="unknown",
                        message=(
                            "completion did not finish successfully: "
                            f"{unknown_finish_reason!r}"
                        ),
                    )

            # Reasoning stays on the event stream; only agent response and tool
            # protocol messages enter history.
            history.append(
                {
                    "role": "assistant",
                    "content": completion.content,
                    "tool_calls": [
                        {
                            "id": tool_call.call_id,
                            "function": {
                                "name": tool_call.name,
                                "arguments": tool_call.arguments,
                            },
                            "type": "function",
                        }
                        for tool_call in completion.tool_calls
                    ],
                }
            )
            yield from _execute_tool_calls(
                self._request.tools,
                completion.tool_calls,
                history,
                self._request.tool_argument_byte_cap,
                should_stop=self._should_stop,
            )
