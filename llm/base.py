"""
Base LLM interface for the Telegram bot.

This module defines the abstract base class that all LLM providers must implement.
This abstraction allows easy switching between different LLM providers (Anthropic, OpenAI, etc.)
without changing the bot's core logic.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class ToolCall:
    """Represents a tool/function call made by the LLM."""
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class Message:
    """
    Represents a chat message.

    Tool calling needs more than role+content: the provider has to be able to
    reconstruct the exact assistant turn that requested a tool, and pair each
    result back to it by id. Providers translate these fields into their own
    wire format (OpenAI `tool_calls` / `role: tool`, Anthropic `tool_use` /
    `tool_result` blocks), so the bot never deals in provider-specific shapes.
    """
    role: str  # 'user', 'assistant', 'system', or 'tool'
    content: str = ""

    # Set on an 'assistant' message that requested one or more tools.
    tool_calls: Optional[List[ToolCall]] = None

    # Set on a 'tool' message; must match the id of the originating ToolCall.
    tool_call_id: Optional[str] = None
    name: Optional[str] = None  # tool name, for logging and OpenAI's optional field


@dataclass
class LLMResponse:
    """Represents the response from an LLM."""
    content: str
    tool_calls: Optional[List[ToolCall]] = None
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, int]] = None


class BaseLLM(ABC):
    """
    Abstract base class for LLM providers.

    All LLM implementations (Anthropic, OpenAI, etc.) inherit from this class and
    implement `generate`. `supports_tool_calling` is concrete and honours the
    `supports_tools` flag; override it only to add a capability check on top.
    """

    def __init__(self, api_key: str, model: str, **kwargs):
        """
        Initialize the LLM provider.

        Args:
            api_key: API key for the LLM provider
            model: Model name/identifier to use
            **kwargs: Additional provider-specific configuration. `supports_tools`
                is honoured by every provider as an operator-facing kill switch.
        """
        self.api_key = api_key
        self.model = model
        self.config = kwargs
        # Every subclass must respect this. It used to be read only by
        # OpenAICompatibleLLM, so ENABLE_TOOLS=false silently did nothing on the
        # anthropic and openai providers.
        self._supports_tools = kwargs.get("supports_tools", True)

    @abstractmethod
    def generate(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs
    ) -> LLMResponse:
        """
        Generate a response from the LLM.

        Args:
            messages: List of conversation messages
            tools: Optional list of tool definitions for function calling
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 to 1.0)
            **kwargs: Additional provider-specific parameters

        Returns:
            LLMResponse object containing the generated content and any tool calls
        """
        pass

    def supports_tool_calling(self) -> bool:
        """
        Whether tool calling is available for this provider right now.

        Defaults to the `supports_tools` flag. Override only to add a
        provider-side capability check, and keep honouring the flag -- an
        operator setting ENABLE_TOOLS=false must always win.

        Returns:
            True if the provider supports tool calling, False otherwise
        """
        return self._supports_tools
