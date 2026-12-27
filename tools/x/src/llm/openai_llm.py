import os
from pathlib import Path

import httpx
from openai import OpenAI

from .interface import LLM


def _usage_dict(usage) -> dict | None:
    """Serialize an OpenAI usage object into a plain dict, normalising field names."""
    if usage is None:
        return None
    dump = getattr(usage, "model_dump", None)
    data = None
    if callable(dump):
        try:
            data = dump()
        except Exception:
            data = None
    if data is None:
        try:
            data = dict(usage)
        except (TypeError, ValueError):
            return {"raw": str(usage)}
    if isinstance(data, dict):
        # The Responses API reports input_tokens/output_tokens; downstream
        # consumers (llm_poc_usage) read prompt_tokens/completion_tokens.
        data.setdefault("prompt_tokens", data.get("input_tokens"))
        data.setdefault("completion_tokens", data.get("output_tokens"))
        data.setdefault(
            "total_tokens",
            (data.get("prompt_tokens") or 0) + (data.get("completion_tokens") or 0),
        )
    return data


def _is_responses_model(model: str, base_url: str) -> bool:
    """OpenAI's sol-series models report usage only via the Responses API."""
    host = (base_url or "").lower()
    return "-sol" in model.lower() and ("api.openai.com" in host or not host)


def _load_openai_api_key_from_dotenv() -> str | None:
    """Load OPENAI_API_KEY from a nearby .env file without printing secrets."""
    for directory in (Path.cwd(), *Path.cwd().parents):
        dotenv = directory / ".env"
        if not dotenv.is_file():
            continue
        try:
            for raw_line in dotenv.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                if key.strip() != "OPENAI_API_KEY":
                    continue
                value = value.strip().strip("'\"")
                return value or None
        except OSError:
            continue
    return None


class OpenAILLM(LLM):
    """OpenAI chat-completions implementation of the LLM interface."""

    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        api_key: str | None = None,
        temperature: float = 0.0,
        base_url: str | None = None,
    ) -> None:
        api_key = (
            api_key
            or os.environ.get("OPENAI_API_KEY")
            or _load_openai_api_key_from_dotenv()
        )
        if not api_key:
            raise RuntimeError(
                "OpenAI API key not found. Set the OPENAI_API_KEY environment variable "
                "or pass api_key explicitly."
            )
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url or None,
            timeout=httpx.Timeout(180, connect=10),
            max_retries=10,
        )
        self._model = model
        self._base_url = base_url or ""
        self._temperature = temperature
        self.last_usage = None

    def complete(self, system: str, user: str) -> str:
        if os.environ.get("UNSAT_LLM_DEBUG_PROMPTS"):
            print(f"[LLM] system prompt:\n{system}\n", flush=True)
            print(f"[LLM] user prompt:\n{user}\n", flush=True)
        if self._use_responses():
            response = self._client.responses.create(
                model=self._model,
                input=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            self.last_usage = _usage_dict(getattr(response, "usage", None))
            return response.output_text or ""
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=self._temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        self.last_usage = _usage_dict(getattr(response, "usage", None))
        content = response.choices[0].message.content
        return content if content is not None else ""

    def _use_responses(self) -> bool:
        return _is_responses_model(self._model, self._base_url)
