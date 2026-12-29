"""Simple LLM helper supporting Cohere (default) and OpenRouter, JSON mode, and tool calling."""

import json
import os
import re
import time
from typing import Any, Callable, Type, TypeVar

import cohere
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()

T = TypeVar("T", bound=BaseModel)


def _throttle_if_trial():
    """Pause briefly on Cohere free trial (20 RPM limit) so multi-step loops never fail."""
    if os.getenv("COHERE_TRIAL_MODE", "true").lower() == "true":
        time.sleep(3.1)


def _clean_json(raw: str) -> str:
    """Remove markdown code fences if a model wraps JSON output in ```json ... ```."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\\s*", "", text)
        text = re.sub(r"\\s*```$", "", text)
    return text.strip()


class LLMClient:
    """Thin wrapper around Cohere V2 (default) or OpenRouter Chat Completions."""

    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "cohere").strip().lower()
        if self.provider == "openrouter":
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise ValueError("OPENROUTER_API_KEY is missing in .env")
            self.model = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
            base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        else:
            api_key = os.getenv("COHERE_API_KEY")
            if not api_key:
                raise ValueError("COHERE_API_KEY is missing in .env")
            self.model = os.getenv("COHERE_MODEL", "command-a-03-2025")
            self.client = cohere.ClientV2(api_key=api_key)

    def chat_json(self, messages: list[dict[str, Any]], schema_model: Type[T], max_retries: int = 3) -> T:
        """Call LLM in JSON mode and validate against a Pydantic BaseModel."""
        schema_hint = json.dumps(schema_model.model_json_schema(), indent=2)
        augmented = list(messages)
        augmented[-1] = {
            "role": augmented[-1]["role"],
            "content": f"{augmented[-1]['content']}\n\nReturn ONLY valid JSON matching this schema:\n{schema_hint}",
        }

        for attempt in range(max_retries):
            try:
                if self.provider == "cohere":
                    _throttle_if_trial()
                    res = self.client.chat(
                        model=self.model,
                        messages=augmented,
                        temperature=0.0,
                        response_format={"type": "json_object"},
                    )
                    raw = res.message.content[0].text
                else:
                    res = self.client.chat.completions.create(
                        model=self.model,
                        messages=augmented,
                        temperature=0.0,
                        response_format={"type": "json_object"},
                    )
                    raw = res.choices[0].message.content or "{}"
                return schema_model.model_validate_json(_clean_json(raw))
            except (ValidationError, Exception) as exc:
                err = str(exc).lower()
                if ("429" in err or "rate" in err or "too many" in err) and attempt < max_retries - 1:
                    time.sleep(10 * (attempt + 1))
                    continue
                if isinstance(exc, ValidationError) and attempt < max_retries - 1:
                    augmented.append({"role": "user", "content": f"Fix JSON validation error: {exc}"})
                    continue
                raise
        raise RuntimeError("LLM JSON call failed after retries.")

    def run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        execute_fn: Callable[[str, str], Any],
        max_rounds: int = 5,
    ) -> tuple[str, list[str]]:
        """Run tool-calling loop with Cohere V2 or OpenRouter and return (answer_text, tool_logs)."""
        convo = list(messages)
        tool_logs: list[str] = []

        for _ in range(max_rounds):
            if self.provider == "cohere":
                _throttle_if_trial()
                res = self.client.chat(
                    model=self.model,
                    messages=convo,
                    tools=tools,
                    temperature=0.0,
                )
                msg = res.message
                tool_calls = msg.tool_calls or []
                if not tool_calls:
                    text = "".join(c.text for c in (msg.content or []) if hasattr(c, "text"))
                    return text or "Done.", tool_logs

                convo.append(msg)
                for tc in tool_calls:
                    fn_name = tc.function.name
                    fn_args = tc.function.arguments or "{}"
                    tool_logs.append(f"{fn_name}({fn_args})")
                    result = execute_fn(fn_name, fn_args)
                    convo.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": [{
                            "type": "document",
                            "document": {"data": json.dumps(result, ensure_ascii=False, default=str)},
                        }],
                    })
            else:
                res = self.client.chat.completions.create(
                    model=self.model,
                    messages=convo,
                    tools=tools,
                    tool_choice="auto",
                    temperature=0.0,
                )
                msg = res.choices[0].message
                tool_calls = msg.tool_calls or []
                if not tool_calls:
                    return msg.content or "Done.", tool_logs

                convo.append(msg.model_dump(exclude_none=True))
                for tc in tool_calls:
                    fn_name = tc.function.name
                    fn_args = tc.function.arguments or "{}"
                    tool_logs.append(f"{fn_name}({fn_args})")
                    result = execute_fn(fn_name, fn_args)
                    convo.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False, default=str),
                    })

        return "I gathered the tool results above; please refine your question if you need more detail.", tool_logs
