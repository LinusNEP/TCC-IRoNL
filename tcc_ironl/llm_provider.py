"""One chat interface over the LLM providers TCC-IRoNL supports.

Every provider implements ``chat(system_message, user_prompt) -> str``. On a request error the provider logs it and returns :data:`FALLBACK_REPLY`, so the robot answers politely.

``endpoint`` and ``timeout`` come from ``models/llm_endpoint`` and ``models/llm_timeout_seconds`` in ``config.yaml``. An empty endpoint means the provider's public API.
"""

from typing import Dict, Optional, Type

import requests

from ._log import logerr, logwarn

FALLBACK_REPLY = "I'm sorry, I couldn't process that request."

#: Model used when ``models/llm_name`` is empty. Check each provider's model
#: list before relying on these: hosted model names are retired regularly.
DEFAULT_MODELS = {
    "openai": "gpt-6-luna",
    "claude": "claude-sonnet-5-5",
    "gemini": "gemini-3.5-flash",
    "deepseek": "deepseek-v4-flash",
    "llama.cpp": "",
}


class BaseLLMProvider:
    name = "LLM"
    default_endpoint: Optional[str] = None

    def __init__(
        self,
        api_key: Optional[str],
        model_name: Optional[str],
        max_tokens: int = 500,
        temperature: Optional[float] = 0,
        endpoint: Optional[str] = None,
        timeout: float = 30,
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.max_tokens = int(max_tokens)
        self.temperature = temperature
        self.endpoint = endpoint or self.default_endpoint
        self.timeout = timeout

    def chat(self, system_message: str, user_prompt: str) -> str:
        try:
            return (self._chat(system_message, user_prompt) or "").strip()
        except Exception as e:  # network, auth, quota, malformed reply
            logerr(f"{self.name} API error: {e}")
            return FALLBACK_REPLY

    def _chat(self, system_message: str, user_prompt: str) -> str:
        raise NotImplementedError

    def _post(self, url: str, payload: dict, headers: Optional[dict] = None) -> dict:
        response = requests.post(url, json=payload, headers=headers or {}, timeout=self.timeout)
        response.raise_for_status()
        return response.json()


class OpenAIProvider(BaseLLMProvider):
    """OpenAI Chat Completions, or any OpenAI-compatible server via ``endpoint``."""

    name = "OpenAI"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from openai import OpenAI  # optional dependency: pip install tcc-ironl[openai]

        self.client = OpenAI(api_key=self.api_key, base_url=self.endpoint, timeout=self.timeout)

    def _chat(self, system_message, user_prompt):
        kwargs = dict(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_prompt},
            ],
            max_completion_tokens=self.max_tokens,
        )
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as e:
            # Reasoning models only accept the default temperature.
            if "temperature" in kwargs and "temperature" in str(e):
                logwarn(f"{self.model_name} rejected temperature={self.temperature}; retrying without it")
                kwargs.pop("temperature")
                response = self.client.chat.completions.create(**kwargs)
            else:
                raise
        return response.choices[0].message.content


class DeepSeekProvider(BaseLLMProvider):
    name = "DeepSeek"
    default_endpoint = "https://api.deepseek.com/chat/completions"

    def _chat(self, system_message, user_prompt):
        data = self._post(
            self.endpoint,
            {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
            },
            {"Authorization": f"Bearer {self.api_key}"},
        )
        return data["choices"][0]["message"]["content"]


class LlamaCppProvider(BaseLLMProvider):
    """A local llama.cpp server (``llama-server``) ``/completion`` endpoint."""

    name = "Llama.cpp"
    default_endpoint = "http://localhost:8000/completion"

    def _chat(self, system_message, user_prompt):
        prompt = f"{system_message}\n{user_prompt}" if system_message else user_prompt
        data = self._post(
            self.endpoint,
            {"prompt": prompt, "n_predict": self.max_tokens, "temperature": self.temperature},
        )
        return data.get("content", "")


class ClaudeProvider(BaseLLMProvider):
    """Anthropic Messages API."""

    name = "Claude"
    default_endpoint = "https://api.anthropic.com/v1/messages"

    def _chat(self, system_message, user_prompt):
        payload = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "system": system_message,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        data = self._post(
            self.endpoint,
            payload,
            {"x-api-key": self.api_key or "", "anthropic-version": "2023-06-01"},
        )
        return "".join(block.get("text", "") for block in data["content"] if block.get("type") == "text")


class GeminiProvider(BaseLLMProvider):
    """Google Gemini ``generateContent``; the API key is sent in the ``x-goog-api-key`` header."""

    name = "Gemini"
    default_endpoint = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def _chat(self, system_message, user_prompt):
        generation_config = {"maxOutputTokens": self.max_tokens}
        if self.temperature is not None:
            generation_config["temperature"] = self.temperature
        data = self._post(
            self.endpoint.format(model=self.model_name),
            {
                "systemInstruction": {"parts": [{"text": system_message}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": generation_config,
            },
            {"x-goog-api-key": self.api_key or ""},
        )
        candidate = data["candidates"][0]
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text:
            logwarn(f"Gemini returned no text (finishReason={candidate.get('finishReason')})")
        return text


class LLMProviderFactory:
    provider_classes: Dict[str, Type[BaseLLMProvider]] = {
        "openai": OpenAIProvider,
        "deepseek": DeepSeekProvider,
        "llama.cpp": LlamaCppProvider,
        "claude": ClaudeProvider,
        "gemini": GeminiProvider,
    }

    @classmethod
    def create_provider(
        cls,
        provider_name: str,
        api_key: Optional[str],
        model_name: Optional[str],
        max_tokens: int = 500,
        temperature: Optional[float] = 0,
        endpoint: Optional[str] = None,
        timeout: float = 30,
    ) -> BaseLLMProvider:
        if provider_name not in cls.provider_classes:
            raise ValueError(
                f"Unsupported LLM provider: {provider_name!r}. "
                f"Choose one of: {', '.join(cls.provider_classes)}"
            )
        return cls.provider_classes[provider_name](
            api_key,
            model_name or DEFAULT_MODELS[provider_name],
            max_tokens,
            temperature,
            endpoint or None,
            timeout,
        )
