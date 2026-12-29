"""One reply, one move: a Harbor agent without tools, for tasks that are played with a `play` command.

    PYTHONPATH=. harbor run -p benchmarks/ring_deduction_turns -e docker \
        -a benchmarks.agents.one_move:OneMoveAgent -m anthropic/claude-sonnet-5-6

Every turn is a new conversation that holds the task's instruction and the current state, nothing else.
The last JSON object of the reply is the move. The game judges it and counts the attempts, not this file.
"""

import asyncio
import json
import os
import shlex
from typing import Any, TextIO

import litellm
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

TURN = """

---

You have no terminal in this game. Your reply is your move: its last JSON object is passed to `play`.

Current state:
{state}

It is your turn. Give a brief explanation of your move, followed by the move as one JSON object."""


# Kaggle's runner puts every model behind one proxy and gives a custom agent only these two variables.
PROXY = {
    "anthropic": ("anthropic/", "anthropic"),
    "google": ("gemini/", "genai"),
    "openai": ("openai/responses/", "openapi"),
}
MAX_MOVE_CHARS = 2000  # the game refuses anything over 1,000; the container refuses very long commands
RETRY_WAITS = (5, 15, 45, 120, 300, 600)  # seconds; an outage must not end the game
TRANSIENT = (
    litellm.RateLimitError,
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
    litellm.APIConnectionError,
    litellm.APIError,
    litellm.Timeout,
)


def route(model: str) -> dict[str, Any]:
    base = (os.environ.get("MODEL_PROXY_URL") or os.environ.get("MODEL_PROXY_BASE_URL") or "").rstrip("/")
    if not base:
        return {"model": model}
    for suffix in ("/openapi/v1", "/anthropic/v1", "/openapi", "/anthropic", "/genai"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    provider, _, name = model.partition("/")
    prefix, path = PROXY.get(provider, (f"openai/{provider}/", "openapi"))
    key = os.environ["MODEL_PROXY_API_KEY"]
    return {"model": prefix + name, "api_base": f"{base}/{path}", "api_key": key}


def last_json_object(text: str) -> str:
    """The last complete JSON object that is not inside another one, or an empty string."""
    found, start = "", text.find("{")
    while start >= 0:
        try:
            _, end = json.JSONDecoder().raw_decode(text, start)
            found = text[start:end]
        except ValueError:
            end = start + 1
        start = text.find("{", end)
    return found


class OneMoveAgent(BaseAgent):
    def __init__(
        self,
        *args: Any,
        reasoning_effort: str | None = None,
        max_tokens: int = 65536,
        model_info: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._call: dict[str, Any] = {"max_tokens": max_tokens, "timeout": 1200} | route(self.model_name)
        if reasoning_effort:
            self._call["reasoning_effort"] = reasoning_effort
        if model_info:  # prices of a model that LiteLLM does not know yet
            litellm.register_model({self.model_name: model_info})

    @staticmethod
    def name() -> str:
        return "one-move"

    def version(self) -> str:
        return "1"

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        context.n_input_tokens = context.n_output_tokens = 0
        state = await self._play(environment)
        with (self.logs_dir / "turns.jsonl").open("w", encoding="utf-8") as log:
            while not json.loads(state)["done"]:
                prompt = instruction + TURN.format(state=state)
                reply = await self._ask(prompt, log)
                choice = reply.choices[0] if reply.choices else None
                text = (choice and choice.message.content) or ""
                text = text.encode("utf-8", "replace").decode()  # half an emoji cannot be sent
                move = last_json_object(text)[:MAX_MOVE_CHARS]
                turn = {
                    "state": json.loads(state),
                    "reply": text,
                    "move": move,
                    "finish_reason": choice and choice.finish_reason,
                    "usage": reply.usage.model_dump(),
                }
                log.write(json.dumps(turn, ensure_ascii=False, default=str) + "\n")
                log.flush()
                context.n_input_tokens += reply.usage.prompt_tokens
                context.n_output_tokens += reply.usage.completion_tokens
                context.cost_usd = (context.cost_usd or 0.0) + (
                    reply._hidden_params.get("response_cost") or 0.0
                )
                state = await self._play(environment, move)

    async def _ask(self, prompt: str, log: TextIO) -> Any:
        for wait in (*RETRY_WAITS, None):
            try:
                return await litellm.acompletion(
                    messages=[{"role": "user", "content": prompt}], **self._call
                )
            except TRANSIENT as error:
                log.write(json.dumps({"error": str(error), "retry_in_sec": wait}) + "\n")
                log.flush()
                if wait is None:
                    raise
                await asyncio.sleep(wait)

    async def _play(self, environment: BaseEnvironment, *move: str) -> str:
        result = await environment.exec(shlex.join(["play", *move]))
        if result.return_code != 0:
            raise RuntimeError(f"play failed: {result.stderr or result.stdout}")
        return (result.stdout or "").strip()
