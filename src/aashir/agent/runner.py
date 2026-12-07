"""Construction of caller-owned agent run scopes."""

from openai import OpenAI

from aashir.agent.contracts import AgentRequest
from aashir.agent.run import AgentRun


def run_agent(client: OpenAI, request: AgentRequest) -> AgentRun:
    """Start one agent run over the caller's client, prompt, and tools.

    Iterate the run inside its scope. Leaving the scope closes the response
    stream this run opened, including after ``break`` or a consumer exception.
    Read ``run.outcome`` after closing to inspect completion and cleanup.
    Construction does not read configuration, credentials, instructions, or
    the working directory.

    Args:
        client: Caller-owned OpenAI client used for each model round. The
            caller closes it after all of its runs finish.
        request: Model, starting messages, selected tools, limits, and optional
            application id.

    Returns:
        The run. Its iteration yields answer, reasoning, tool, and turn events.
    """
    return AgentRun(client, request)
