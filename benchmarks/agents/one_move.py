"""One reply, one move: a Harbor agent without tools, for tasks that are played with a `play` command.

    PYTHONPATH=benchmarks harbor run -p benchmarks/ring_deduction_turns -e docker \
        -a agents.one_move:OneMoveAgent -m anthropic/claude-sonnet-5-6

Every turn is a new conversation that holds the task's instruction and the current state, nothing else.
The last JSON object of the reply is the move. The game judges it and counts the attempts, not this file.
"""

import json
import shlex
from typing import Any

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
        self._call: dict[str, Any] = {"max_tokens": max_tokens, "timeout": 1200, "num_retries": 4}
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
                reply = await litellm.acompletion(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    **self._call,
                )
                text = reply.choices[0].message.content or ""
                move = last_json_object(text)
                turn = {
                    "state": json.loads(state),
                    "reply": text,
                    "move": move,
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

    async def _play(self, environment: BaseEnvironment, *move: str) -> str:
        result = await environment.exec(shlex.join(["play", *move]))
        if result.return_code != 0:
            raise RuntimeError(f"play failed: {result.stderr or result.stdout}")
        return (result.stdout or "").strip()
