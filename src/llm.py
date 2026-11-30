"""
LLM 模块 — Google Gemini API (google-genai SDK)

支持从参数、st.secrets["GEMINI_API_KEY"] 或环境变量 GEMINI_API_KEY 读取密钥。
流式返回文本片段，兼容现有 chat_stream 调用方式。
"""

import os
from google import genai
from google.genai import types
import streamlit as st

# ─── 可用模型列表 ─────────────────────────────────────────────────────────────
MODELS: dict[str, str] = {
    #"Gemini 4 Hydrogen ⚡ (推荐)": "gemini-4-hydrogen",
    #"Gemini 3.8 Flash 🚀 (均衡)": "gemini-3.8-flash",
    "Gemini 3.5 Flash-Lite 💨 (轻量快速)": "gemini-3.5-flash-lite",
}

DEFAULT_MODEL = list(MODELS.values())[0]


def _resolve_api_key(api_key: str = "") -> str | None:
    """按 显式参数 -> st.secrets -> 环境变量 的优先级解析 Gemini API Key"""
    cleaned = (api_key or "").strip()
    if cleaned:
        return cleaned
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        pass
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    return env_key or None


@st.cache_resource(show_spinner=False, max_entries=20)
def _get_cached_client(api_key: str | None) -> genai.Client:
    """按 API Key 缓存并复用 Gemini Client 实例"""
    return genai.Client(api_key=api_key)


def get_client(api_key: str = "", hf_token: str = "") -> genai.Client:
    """
    获取 Gemini Client。
    兼容传入 api_key（或旧参数名 hf_token），未传时自动读取 st.secrets / 环境变量。
    """
    raw_key = api_key or hf_token or ""
    return _get_cached_client(_resolve_api_key(raw_key))


def estimate_tokens(text: str) -> int:
    """
    粗略估算文本的 token 数（中英文混合场景）。
    规则：约 3.5 个字符 = 1 个 token
    """
    if not text:
        return 0
    return max(1, int(len(text) / 3.5))


def _convert_messages(messages: list[dict]) -> tuple[str | None, list[types.Content]]:
    """
    将 OpenAI 风格的 messages 列表转换为 Gemini 的 system_instruction 与 contents。
    """
    system_parts: list[str] = []
    contents: list[types.Content] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if not content:
            continue

        if role == "system":
            system_parts.append(content)
        elif role == "assistant":
            contents.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=content)],
                )
            )
        else:
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=content)],
                )
            )

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, contents


def chat_stream(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    api_key: str = "",
    hf_token: str = "",
    max_tokens: int = 768,
    temperature: float = 0.7,
):
    """
    流式调用 Gemini API，返回文本生成器。

    yields:
        str: 每次生成的文本片段
    """
    client = get_client(api_key=api_key, hf_token=hf_token)
    system_instruction, contents = _convert_messages(messages)

    config = types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
        system_instruction=system_instruction,
    )

    try:
        stream = client.models.generate_content_stream(
            model=model,
            contents=contents,
            config=config,
        )
        for chunk in stream:
            if chunk.text:
                yield chunk.text

    except Exception as e:
        err = str(e).lower()
        if "401" in err or "403" in err or "api_key_invalid" in err or "permission_denied" in err:
            yield (
                "\n\n❌ **Gemini API Key 无效或权限不足**\n\n"
                "请检查 `.streamlit/secrets.toml` 或右上角 ⚙️ 中的 `GEMINI_API_KEY`。\n"
                "获取地址：https://aistudio.google.com/"
            )
        elif "429" in err or "resource_exhausted" in err or "quota" in err:
            yield (
                "\n\n⏳ **请求频率或配额已达上限**\n\n"
                "请稍等几秒再试，或检查 Google AI Studio 中的 API 配额。"
            )
        elif "503" in err or "unavailable" in err or "overloaded" in err:
            yield (
                "\n\n⏳ **模型服务暂时繁忙**\n\n"
                "请稍等几秒后重新发送消息。"
            )
        elif "404" in err or "not_found" in err or "model" in err and "not found" in err:
            yield (
                "\n\n❓ **当前 Gemini 模型不可用或已下线**\n\n"
                "请在 ⚙️ 中切换其他模型。"
            )
        else:
            yield f"\n\n❌ **调用出错**：{str(e)}"