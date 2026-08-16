"""
LLM 模块 — HuggingFace Serverless Inference API

无需 GPU，无需付费 API Key。
免费 HF 账号（huggingface.co）可获取 Token，提升请求频率限制。
模型运行在 HuggingFace 云端，本地只做 API 调用。
"""

import streamlit as st
from huggingface_hub import InferenceClient

# ─── 可用模型列表 ─────────────────────────────────────────────────────────────
# 均经过测试，为 HuggingFace Serverless API 当前稳定支持的免费模型
MODELS: dict[str, str] = {
    "Qwen2.5-7B 💬 (推荐)": "Qwen/Qwen2.5-7B-Instruct",
    "DeepSeek-R1-Distill-Qwen-7B 🧠 (推理)": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "Llama-3.1-8B 🦙 (经典)": "meta-llama/Llama-3.1-8B-Instruct",
    #"Qwen2.5-72B-Instruct 💪(全能)": "Qwen/Qwen2.5-72B-Instruct",
}

# 默认模型
DEFAULT_MODEL = list(MODELS.values())[0]


@st.cache_resource(show_spinner=False, max_entries=20)
def _get_cached_client(token_key: str | None) -> InferenceClient:
    """
    【内部安全缓存】创建并缓存 HuggingFace InferenceClient。
    
    安全设计：
    1. 使用 token_key 明确区分不同的 Token 凭证，防止多用户间 Token 覆盖或串用。
    2. 设置 max_entries=20 控制最大缓存实例数，极度节省 Streamlit Cloud 内存。
    """
    return InferenceClient(token=token_key)


def get_client(hf_token: str = "") -> InferenceClient:
    """
    客户端获取对外接口（封装安全规范化逻辑）。
    """
    clean_token = hf_token.strip() or None
    return _get_cached_client(clean_token)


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

    参数：
        messages: OpenAI 格式的消息列表 [{"role": ..., "content": ...}]
        model: HuggingFace 模型 ID
        hf_token: HF Token（可选，空字符串为匿名访问）
        max_tokens: 最大生成 token 数
        temperature: 生成温度（0~1，越高越随机）

    yields:
        str: 每次生成的文本片段
    """
    # 获取与当前 Token 绑定的 Client（安全缓存复用）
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
        elif "503" in err or "loading" in err or "currently loading" in err:
            yield (
                "\n\n⏳ **模型正在云端冷启动中**\n\n"
                "该模型正从 HuggingFace 节点唤醒，请等待约 10-20 秒后重新发送消息。"
            )
        elif "model" in err and ("not found" in err or "unavailable" in err):
            yield (
                "\n\n❓ **当前模型暂时不可用**\n\n"
                "请点击 ⚙️ 切换其他模型，或稍后重试。"
            )
        else:
            yield f"\n\n❌ **调用出错**：{str(e)}"