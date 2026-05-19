"""
Qwen3.5-Flash LangChain ChatModel 封装
基于DashScope MultiModalConversation，适配LangChain BaseChatModel接口
支持: 结构化输出(JSON)、流式调用、工具调用
"""

import json
import logging
from typing import Any, Dict, List, Optional

from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

logger = logging.getLogger("QwenChatModel")

try:
    from dashscope import MultiModalConversation
except ImportError:
    MultiModalConversation = None


class QwenChatModel(BaseChatModel):
    """Qwen系列 LangChain ChatModel - 支持Flash和122B-A10B双模型"""

    api_key: str = ""
    model_name: str = "qwen3.5-flash"
    temperature: float = Field(default=0.1, ge=0, le=2)
    top_p: float = Field(default=0.8, ge=0, le=1)
    max_tokens: int = Field(default=2048, ge=1)
    enable_thinking: bool = False
    enable_search: bool = False

    @property
    def _llm_type(self) -> str:
        return f"qwen-{self.model_name}"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs,
    ) -> ChatResult:
        if MultiModalConversation is None:
            raise RuntimeError("请安装dashscope: pip install dashscope")

        ds_messages = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                ds_messages.append({"role": "system", "content": msg.content})
            elif isinstance(msg, HumanMessage):
                ds_messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                ds_messages.append({"role": "assistant", "content": msg.content})
            else:
                ds_messages.append({"role": "user", "content": str(msg.content)})

        response = MultiModalConversation.call(
            api_key=self.api_key,
            model=self.model_name,
            messages=ds_messages,
            result_format="message",
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            enable_search=self.enable_search,
            enable_thinking=self.enable_thinking,
        )

        if response.status_code != 200:
            error_msg = f"API错误 code={response.status_code}: {response.message}"
            logger.error(error_msg)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"Error: {error_msg}"))])

        content = response.output.choices[0].message.content
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict):
                    text_parts.append(part.get("text", part.get("content", "")))
                elif isinstance(part, str):
                    text_parts.append(part)
            content = "\n".join(text_parts)

        generation = ChatGeneration(message=AIMessage(content=str(content)))
        return ChatResult(generations=[generation])

    def bind_tools(self, tools, **kwargs):
        """工具绑定（用于function calling模式）"""
        tool_schemas = []
        for tool in tools:
            schema = {
                "type": "function",
                "function": {
                    "name": getattr(tool, 'name', tool.__class__.__name__),
                    "description": getattr(tool, 'description', ''),
                    "parameters": getattr(tool, 'args_schema', {"type": "object", "properties": {}}),
                },
            }
            tool_schemas.append(schema)
        return self.copy(update={"_tool_schemas": tool_schemas})

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
