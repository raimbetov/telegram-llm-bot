"""
Concrete implementations of LLM providers.

This module contains implementations for:
- Anthropic (Claude)
- OpenAI (GPT models)
- Cheaper Inference and FreeAI (fixed endpoints and dedicated credentials)
- OpenAI-compatible APIs (Nebius, SambaNova, Together, DeepSeek, Groq, etc.)

Tool definitions are written once in Anthropic's canonical shape
(`name` / `description` / `input_schema`) and each provider translates them
into its own wire format. The same applies to tool call/result plumbing:
`bot.py` only ever handles `Message` and `ToolCall`, never provider JSON.
"""

import json
import logging
import os
from typing import List, Dict, Any, Optional

from llm.base import BaseLLM, Message, LLMResponse, ToolCall

logger = logging.getLogger(__name__)


def _parse_arguments(raw: str) -> Dict[str, Any]:
    """
    Parse a JSON tool-argument blob emitted by a model.

    Models occasionally emit malformed JSON. Returning {} lets the tool layer
    report a useful "missing argument" error instead of crashing the handler.
    """
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as e:
        logger.warning(f"Could not parse tool arguments {raw!r}: {e}")
        return {}
    return parsed if isinstance(parsed, dict) else {}


# ---------------------------------------------------------------------------
# OpenAI translation
# ---------------------------------------------------------------------------

def _to_openai_tools(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert canonical tool definitions to OpenAI's function-calling format.

    OpenAI's FunctionDefinition takes the JSON Schema under `parameters`.
    Anthropic calls the same field `input_schema`. Passing `input_schema`
    through unchanged means OpenAI sees no parameters at all and the model
    calls the tool with `{}` -- which is exactly what used to happen here.
    """
    converted = []
    for tool in tools:
        function: Dict[str, Any] = {"name": tool["name"]}
        if tool.get("description"):
            function["description"] = tool["description"]
        schema = tool.get("input_schema") or tool.get("parameters")
        if schema is not None:
            function["parameters"] = schema
        converted.append({"type": "function", "function": function})
    return converted


def _to_openai_messages(messages: List[Message]) -> List[Dict[str, Any]]:
    """Convert Messages to OpenAI chat format, preserving tool call linkage."""
    converted: List[Dict[str, Any]] = []

    for msg in messages:
        if msg.role == "tool":
            converted.append({
                "role": "tool",
                "tool_call_id": msg.tool_call_id,
                "content": msg.content,
            })
        elif msg.role == "assistant" and msg.tool_calls:
            converted.append({
                "role": "assistant",
                # OpenAI requires content to be null, not "", alongside tool_calls
                "content": msg.content or None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ],
            })
        else:
            converted.append({"role": msg.role, "content": msg.content})

    return converted


# ---------------------------------------------------------------------------
# Anthropic translation
# ---------------------------------------------------------------------------

def _to_anthropic_messages(messages: List[Message]) -> List[Dict[str, Any]]:
    """
    Convert Messages to Anthropic's content-block format.

    Two Anthropic-specific constraints are handled here:
      - tool results are `tool_result` blocks on a *user* message, not a role
        of their own;
      - roles must strictly alternate, so consecutive same-role messages are
        merged into one (several tool results after a multi-tool turn collapse
        into a single user message, as the API expects).
    """
    pairs: List[tuple] = []  # (role, [blocks])

    for msg in messages:
        if msg.role == "system":
            continue

        if msg.role == "tool":
            role = "user"
            blocks = [{
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": msg.content,
            }]
        elif msg.role == "assistant" and msg.tool_calls:
            role = "assistant"
            blocks = []
            if msg.content:  # Anthropic rejects empty text blocks
                blocks.append({"type": "text", "text": msg.content})
            blocks.extend(
                {
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": tc.arguments,
                }
                for tc in msg.tool_calls
            )
        else:
            if not msg.content:
                continue
            role = msg.role
            blocks = [{"type": "text", "text": msg.content}]

        if not blocks:
            continue

        if pairs and pairs[-1][0] == role:
            pairs[-1][1].extend(blocks)
        else:
            pairs.append((role, blocks))

    return [{"role": role, "content": blocks} for role, blocks in pairs]


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

class AnthropicLLM(BaseLLM):
    """Anthropic Claude implementation."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-5", **kwargs):
        super().__init__(api_key, model, **kwargs)
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key)
        except ImportError:
            raise ImportError("Please install anthropic: pip install anthropic")

    def generate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs
    ) -> LLMResponse:
        """Generate response using Anthropic API."""
        # Anthropic takes system prompts as a top-level param, not as messages
        system_messages = [msg.content for msg in messages if msg.role == "system"]

        api_params = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": _to_anthropic_messages(messages),
        }

        if system_messages:
            api_params["system"] = "\n\n".join(system_messages)

        if tools:
            api_params["tools"] = tools  # already in Anthropic's canonical shape

        try:
            response = self.client.messages.create(**api_params)

            content = ""
            tool_calls = []

            for block in response.content:
                if block.type == "text":
                    content += block.text
                elif block.type == "tool_use":
                    tool_calls.append(
                        ToolCall(
                            id=block.id,
                            name=block.name,
                            arguments=block.input or {},
                        )
                    )

            usage = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            }

            return LLMResponse(
                content=content,
                tool_calls=tool_calls if tool_calls else None,
                finish_reason=response.stop_reason,
                usage=usage
            )

        except Exception as e:
            logger.error(f"Anthropic API error: {e}")
            raise


class OpenAILLM(BaseLLM):
    """OpenAI implementation."""

    def __init__(self, api_key: str, model: str = "gpt-4o", base_url: Optional[str] = None, **kwargs):
        super().__init__(api_key, model, **kwargs)
        try:
            import openai
            client_kwargs = {"api_key": api_key}
            if base_url:
                client_kwargs["base_url"] = base_url
            self.client = openai.OpenAI(**client_kwargs)
        except ImportError:
            raise ImportError("Please install openai: pip install openai")

    def _create_completion(self, api_params):
        return self.client.chat.completions.create(**api_params)

    def generate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs
    ) -> LLMResponse:
        """Generate response using OpenAI API."""
        api_params = {
            "model": self.model,
            "messages": _to_openai_messages(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        if tools:
            api_params["tools"] = _to_openai_tools(tools)

        try:
            response = self._create_completion(api_params)

            message = response.choices[0].message
            content = message.content or ""
            tool_calls = []

            if message.tool_calls:
                for tc in message.tool_calls:
                    tool_calls.append(
                        ToolCall(
                            id=tc.id,
                            name=tc.function.name,
                            arguments=_parse_arguments(tc.function.arguments),
                        )
                    )

            usage = {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            } if response.usage else None

            return LLMResponse(
                content=content,
                tool_calls=tool_calls if tool_calls else None,
                finish_reason=response.choices[0].finish_reason,
                usage=usage
            )

        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise


class OpenAICompatibleLLM(OpenAILLM):
    """
    OpenAI-compatible API implementation.

    Works with providers that implement OpenAI's API format:
    - DeepSeek
    - Nebius AI Studio
    - SambaNova
    - Together AI
    - Groq
    - Local deployments (vLLM, text-generation-webui, etc.)
    """

    def __init__(self, api_key: str, model: str, base_url: str, **kwargs):
        if not base_url:
            raise ValueError("base_url is required for OpenAI-compatible providers")
        super().__init__(api_key, model, base_url, **kwargs)
        logger.info(
            f"Initialized OpenAI-compatible provider with base_url: {base_url} "
            f"(tools: {self.supports_tool_calling()})"
        )


class _HostedError(RuntimeError):
    """Expose status for bot retries without logging the response body."""

    def __init__(self, status_code: int):
        self.status_code = status_code
        super().__init__(f"Chat completion failed (HTTP {status_code})")


class _HostedLLM(OpenAILLM):
    """Reuse OpenAI message translation without inheriting its credentials."""

    prefix: str
    base_url: str
    default_model: str
    headers = None

    def __init__(self, model: Optional[str] = None, **kwargs):
        import openai

        name = f"{self.prefix}_API_KEY"
        key = os.getenv(name, "").strip(" ")
        if not key or not key.isascii() or not key.isprintable() or " " in key:
            raise ValueError(f"Set {name} to a valid API key")
        if os.getenv("OPENAI_CUSTOM_HEADERS"):
            raise ValueError("Unset OPENAI_CUSTOM_HEADERS before using this provider")

        model = model or os.getenv(f"{self.prefix}_MODEL", "").strip() or self.default_model
        BaseLLM.__init__(self, key, model, **kwargs)
        self.client = openai.OpenAI(
            api_key=key,
            base_url=self.base_url,
            default_headers=self.headers,
            http_client=openai.DefaultHttpxClient(follow_redirects=False),
            max_retries=0,  # generate_with_retry owns the retry budget
        )
        # The SDK otherwise forwards these values from OPENAI_* variables.
        self.client.organization = self.client.project = None

    def _create_completion(self, api_params):
        import openai

        if not self.supports_tool_calling():
            api_params.pop("tools", None)
        try:
            response = super()._create_completion(api_params)
        except openai.APIStatusError as exc:
            raise _HostedError(exc.status_code) from None
        except openai.APIConnectionError:
            raise ConnectionError("Could not reach the chat API") from None
        message = response.choices[0].message
        if message.tool_calls and not api_params.get("tools"):
            raise ValueError("Received an unexpected tool call")
        if message.refusal:
            message.content = message.refusal
            message.tool_calls = None
        return response


class CheaperInferenceLLM(_HostedLLM):
    prefix = "CHEAPER_INFERENCE"
    base_url = "https://api.cheaperinference.com/v1"
    default_model = "gpt-4.1-mini"
    headers = {"x-ci-model-lock": "1"}


class FreeAILLM(_HostedLLM):
    prefix = "FREEAI"
    base_url = "https://www.freeai.com/api/v1"
    default_model = "auto/chat:free"

    def _create_completion(self, api_params):
        # Auto can choose models that reject custom sampling settings.
        api_params.pop("temperature", None)
        return super()._create_completion(api_params)


HOSTED_PROVIDERS = {"cheaper-inference": CheaperInferenceLLM, "freeai": FreeAILLM}


def get_llm_provider(
    provider: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    **kwargs
) -> BaseLLM:
    """
    Factory function to get the appropriate LLM provider.

    Args:
        provider: Provider name, including 'cheaper-inference' and 'freeai'
        api_key: Required except for hosted presets, which use dedicated env vars
        model: Model name to use
        base_url: Base URL for OpenAI-compatible providers
        **kwargs: Additional provider-specific configuration

    Returns:
        BaseLLM instance

    Raises:
        ValueError: If provider is not supported
    """
    provider = provider.lower()

    if provider in HOSTED_PROVIDERS:
        if api_key is not None or base_url is not None:
            raise ValueError(f"{provider} uses a dedicated key and a fixed endpoint")
        return HOSTED_PROVIDERS[provider](model=model, **kwargs)

    if api_key is None or model is None:
        raise ValueError("api_key and model are required for this provider")

    if provider == "anthropic":
        return AnthropicLLM(api_key, model, **kwargs)
    elif provider == "openai":
        return OpenAILLM(api_key, model, base_url, **kwargs)
    elif provider == "openai-compatible":
        if not base_url:
            raise ValueError("base_url is required for openai-compatible provider")
        return OpenAICompatibleLLM(api_key, model, base_url, **kwargs)
    else:
        raise ValueError(
            f"Unsupported provider: {provider}. "
            f"Supported providers: anthropic, openai, openai-compatible, {', '.join(HOSTED_PROVIDERS)}"
        )
