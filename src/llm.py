# src/llm.py
"""
LLM 模块 — HuggingFace Serverless Inference API

无需 GPU，无需付费 API Key。
免费 HF 账号（huggingface.co）可获取 Token，提升请求频率限制。
模型运行在 HuggingFace 云端，本地只做 API 调用。
"""

import streamlit as st
from huggingface_hub import InferenceClient

# ─── 可用模型列表 ─────────────────────────────────────────────────────────────
# 均为 HuggingFace Serverless Inference 支持的免费开源模型
MODELS: dict[str, str] = {
    "Qwen2.5-7B 💬 (推荐)": "Qwen/Qwen2.5-7B-Instruct",
    "Mistral-7B ⚡": "mistralai/Mistral-7B-Instruct-v0.3",
    "Zephyr-7B 🔬": "HuggingFaceH4/zephyr-7b-beta",
    "Qwen2.5-1.5B 🪶 (轻量)": "Qwen/Qwen2.5-1.5B-Instruct",
}

# 默认模型
DEFAULT_MODEL = list(MODELS.values())[0]


@st.cache_resource
def get_client(hf_token: str = "") -> InferenceClient:
    """
    创建并缓存 HuggingFace InferenceClient。
    st.cache_resource 确保同一 token 只创建一次客户端，避免重复初始化。

    参数：
        hf_token: 可选的 HF Token（免费账号在 huggingface.co/settings/tokens 获取）
                  空字符串表示匿名访问（有更严格的限速）
    """
    # 空字符串统一转为 None（匿名访问）
    token = hf_token.strip() or None
    return InferenceClient(token=token)


def estimate_tokens(text: str) -> int:
    """
    粗略估算文本的 token 数（中英文混合场景）。
    规则：约 3.5 个字符 = 1 个 token（英文约 4，中文约 2-3）
    """
    return max(1, int(len(text) / 3.5))


def chat_stream(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    hf_token: str = "",
    max_tokens: int = 768,
    temperature: float = 0.7,
):
    """
    流式调用 HuggingFace Inference API，返回文本生成器。

    这是一个 Python 生成器函数，每次 yield 一小段文本片段，
    配合 Streamlit 的 st.write_stream() 实现逐字流式输出效果。

    参数：
        messages:    OpenAI 格式的消息列表 [{"role": ..., "content": ...}]
        model:       HuggingFace 模型 ID
        hf_token:    HF Token（可选，空字符串为匿名访问）
        max_tokens:  最大生成 token 数
        temperature: 生成温度（0~1，越高越随机）

    yields:
        str: 每次生成的文本片段
    """
    client = get_client(hf_token)

    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            stream=True,
            temperature=temperature,
        )
        # 逐块 yield 文本片段
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    except Exception as e:
        # 根据错误类型给出用户友好的中文提示
        err = str(e).lower()
        if "401" in err or "unauthorized" in err:
            yield (
                "\n\n❌ **Token 无效或已过期**\n\n"
                "请点击右上角 ⚙️ 检查或更新你的 HuggingFace Token。\n"
                "免费 Token 获取地址：https://huggingface.co/settings/tokens"
            )
        elif "429" in err or "rate limit" in err or "too many" in err:
            yield (
                "\n\n⏳ **请求太频繁，已触及限速**\n\n"
                "请稍等几秒再试。添加免费 HF Token 可提升每日调用额度。"
            )
        elif "model" in err and ("not found" in err or "unavailable" in err):
            yield (
                "\n\n❓ **当前模型暂时不可用**\n\n"
                "请点击 ⚙️ 切换其他模型，或稍后重试。"
            )
        else:
            yield f"\n\n❌ **调用出错**：{str(e)}"
