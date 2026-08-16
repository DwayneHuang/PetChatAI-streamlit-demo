# src/agent.py
"""
Chat Agent 模块

负责管理对话消息结构，提供 Function Calling 扩展接口。

扩展说明：
  如需添加工具/函数调用能力，使用 register_tool() 注册工具函数，
  工具描述会自动注入到 system prompt，Agent 可按需调用。

示例：
    from src.agent import register_tool

    def get_weather(city: str) -> str:
        return f"{city} 今天晴，25°C"

    register_tool(
        name="get_weather",
        func=get_weather,
        description="查询指定城市的当前天气",
    )
"""

from typing import Callable, Any

# ─── Function Calling 工具注册表 ─────────────────────────────────────────────
# 格式：{工具名称: {func, description, parameters}}
# 当前为空，可按需扩展
TOOL_REGISTRY: dict[str, dict] = {}


def register_tool(
    name: str,
    func: Callable,
    description: str,
    parameters: dict | None = None,
) -> None:
    """
    注册一个工具函数，供 Agent 在 function calling 时调用。

    参数：
        name:        工具名称（唯一标识，建议使用 snake_case）
        func:        可调用的工具函数
        description: 工具功能描述（将注入到 system prompt）
        parameters:  参数说明（JSON Schema 格式，可选）
    """
    TOOL_REGISTRY[name] = {
        "func": func,
        "description": description,
        "parameters": parameters or {},
    }


def call_tool(name: str, **kwargs) -> Any:
    """
    执行已注册的工具函数。

    参数：
        name:    工具名称
        **kwargs: 传递给工具函数的关键字参数

    返回：
        工具函数的返回值

    异常：
        ValueError: 工具未注册时抛出
    """
    if name not in TOOL_REGISTRY:
        raise ValueError(f"工具 '{name}' 未注册，请先调用 register_tool() 注册")
    return TOOL_REGISTRY[name]["func"](**kwargs)


def _append_tool_hints(system_prompt: str) -> str:
    """
    将已注册工具的描述追加到 system prompt（内部函数）。
    TOOL_REGISTRY 为空时原样返回 system_prompt，无额外开销。
    """
    if not TOOL_REGISTRY:
        return system_prompt

    hints = "\n\n---\n可用工具列表：\n"
    for tool_name, info in TOOL_REGISTRY.items():
        hints += f"- **{tool_name}**: {info['description']}\n"
    hints += "---"

    return system_prompt + hints


def build_messages(
    history: list[dict],
    system_prompt: str,
    user_input: str,
) -> list[dict]:
    """
    构建发送给 LLM 的完整消息列表。

    消息结构：[system] + [历史对话] + [当前用户输入]

    参数：
        history:       历史对话记录（每条含 role 和 content 字段）
        system_prompt: 系统提示词（会自动追加工具提示，如已注册）
        user_input:    当前用户的输入文本

    返回：
        符合 OpenAI Chat Completions 格式的消息列表
    """
    # System 消息（含工具提示）
    effective_prompt = _append_tool_hints(system_prompt)
    messages: list[dict] = [
        {"role": "system", "content": effective_prompt}
    ]

    # 追加历史对话（只保留 role 和 content，过滤掉 _meta 等内部字段）
    for msg in history:
        if msg.get("role") in ("user", "assistant"):
            messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })

    # 追加当前用户输入
    messages.append({"role": "user", "content": user_input})

    return messages
