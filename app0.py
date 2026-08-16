# app.py
"""
🐾 Pet Chat AI — 宠物主题 AI 聊天助手

UI 风格：Ollama 极简黑白设计系统（参考 DESIGN-ollama.md）
  - 纯白画布 #ffffff，无渐变无阴影
  - 黑色 pill 按钮（border-radius: 9999px）
  - 系统字体 ui-sans-serif，无装饰
  - Hairline 边框 #e5e5e5

LLM：HuggingFace Serverless Inference API（免费，无需付费 API）
  - 默认模型：Qwen/Qwen2.5-7B-Instruct
  - 可选免费 HF Token 提升限速额度

运行：
    streamlit run app.py

部署：
    上传到 GitHub → Streamlit Community Cloud 一键部署
"""

import time
import streamlit as st
from pathlib import Path

from src.llm import MODELS, DEFAULT_MODEL, chat_stream, estimate_tokens
from src.agent import build_messages

# ═══════════════════════════════════════════════════════════════════════════════
# 1. 页面配置（必须是首个 Streamlit 调用）
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="🐾 Pet Chat AI",
    page_icon="🐾",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ═══════════════════════════════════════════════════════════════════════════════
# 2. CSS 注入 — Ollama 极简黑白设计系统
# ═══════════════════════════════════════════════════════════════════════════════
def inject_css() -> None:
    """注入全局 CSS，还原 Ollama 的极简黑白设计语言"""
    st.markdown(
        """
<style>
/* ──────── 全局基础 ──────── */
html, body, .stApp {
    background-color: #ffffff !important;
    font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,
                 "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
    color: #000000;
}

/* 去除 Streamlit 默认装饰元素 */
#MainMenu, footer, .stDecoration          { visibility: hidden; height: 0; }
header[data-testid="stHeader"]            { background: transparent !important; height: 0 !important; }
[data-testid="stToolbar"]                 { display: none; }

/* 内容区居中 + 底部留出输入框空间 */
.main .block-container {
    max-width: 720px !important;
    padding: 16px 20px 160px !important;
    margin: 0 auto !important;
}

/* ──────── 聊天消息气泡 ──────── */
[data-testid="stChatMessage"] {
    background:    #ffffff !important;
    border:        1px solid #e5e5e5 !important;
    border-radius: 12px !important;
    padding:       14px 18px !important;
    margin-bottom: 10px !important;
    box-shadow:    none !important;
}

/* ──────── 底部聊天输入框 — pill 化 ──────── */
[data-testid="stChatInput"] {
    border-top: 1px solid #e5e5e5;
    background: #ffffff;
}
[data-testid="stChatInput"] textarea {
    border-radius: 9999px !important;
    border:        1px solid #e5e5e5 !important;
    padding:       10px 20px !important;
    font-size:     15px !important;
    background:    #fafafa !important;
    resize:        none !important;
    transition:    border-color 0.15s, background 0.15s !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #000000 !important;
    background:   #ffffff !important;
    box-shadow:   none !important;
    outline:      none !important;
}
/* 发送按钮 — 黑色 pill */
[data-testid="stChatInput"] button {
    border-radius: 9999px !important;
    background:    #000000 !important;
    color:         #ffffff !important;
    border:        none !important;
}

/* ──────── 通用按钮 — pill 化 ──────── */
.stButton > button {
    border-radius: 9999px !important;
    font-weight:   500 !important;
    font-size:     14px !important;
    transition:    opacity 0.15s, border-color 0.15s !important;
    cursor:        pointer !important;
    border:        none !important;
    line-height:   1 !important;
}
/* Primary — 黑色实心 pill */
.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"] {
    background: #000000 !important;
    color:      #ffffff !important;
    padding:    8px 20px !important;
    height:     36px !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="baseButton-primary"]:hover {
    opacity: 0.82 !important;
}
/* Secondary — 白色描边 pill */
.stButton > button[kind="secondary"],
.stButton > button[data-testid="baseButton-secondary"] {
    background: #ffffff !important;
    color:      #000000 !important;
    border:     1px solid #d4d4d4 !important;
    padding:    8px 20px !important;
    height:     36px !important;
}
.stButton > button[kind="secondary"]:hover,
.stButton > button[data-testid="baseButton-secondary"]:hover {
    border-color: #000000 !important;
}

/* ──────── Text Input — pill 化 ──────── */
.stTextInput > div > div > input {
    border-radius: 9999px !important;
    border:        1px solid #e5e5e5 !important;
    padding:       8px 18px !important;
    height:        40px !important;
    font-size:     14px !important;
    background:    #fafafa !important;
    transition:    border-color 0.15s, background 0.15s !important;
}
.stTextInput > div > div > input:focus {
    border-color: #000000 !important;
    background:   #ffffff !important;
    box-shadow:   none !important;
}

/* ──────── Selectbox — pill 化 ──────── */
.stSelectbox > div > div {
    border-radius: 9999px !important;
    border:        1px solid #e5e5e5 !important;
    background:    #fafafa !important;
    font-size:     14px !important;
}
.stSelectbox > div > div:focus-within {
    border-color: #000000 !important;
    box-shadow:   none !important;
}

/* ──────── Textarea ──────── */
.stTextArea textarea {
    border-radius: 12px !important;
    border:        1px solid #e5e5e5 !important;
    font-size:     14px !important;
    line-height:   1.6 !important;
    transition:    border-color 0.15s !important;
}
.stTextArea textarea:focus {
    border-color: #000000 !important;
    box-shadow:   none !important;
}

/* ──────── 分隔线 ──────── */
hr {
    border:     none !important;
    border-top: 1px solid #e5e5e5 !important;
    margin:     8px 0 !important;
}

/* ──────── Dialog ──────── */
[data-testid="stDialog"] > div {
    border-radius: 12px !important;
    border:        1px solid #e5e5e5 !important;
    box-shadow:    0 4px 24px rgba(0,0,0,0.06) !important;
}

/* ──────── Expander ──────── */
[data-testid="stExpander"] {
    border:        1px solid #e5e5e5 !important;
    border-radius: 12px !important;
    overflow:      hidden !important;
}

/* ──────── Alert / Info ──────── */
.stAlert {
    border-radius:  12px !important;
    border-left:    none !important;
    font-size:      14px !important;
}

/* ──────── Caption ──────── */
.stCaption { color: #737373 !important; font-size: 12px !important; }

/* ──────── 自定义 Hero 欢迎区 ──────── */
.hero {
    text-align: center;
    padding:    56px 24px 32px;
}
.hero-icon {
    font-size:     52px;
    margin-bottom: 16px;
    display:       block;
}
.hero-title {
    font-size:   34px;
    font-weight: 500;
    line-height: 1.15;
    color:       #000000;
    margin:      0 0 12px;
}
.hero-sub {
    font-size:   16px;
    color:       #737373;
    line-height: 1.5;
    margin:      0;
}
.hero-hint {
    font-size:   14px;
    font-weight: 500;
    color:       #000000;
    margin:      32px 0 12px;
}

/* ──────── 累计统计暗色条 ──────── */
.stats-bar {
    background:    #171717;
    color:         #ffffff;
    border-radius: 12px;
    padding:       10px 18px;
    font-size:     13px;
    display:       flex;
    gap:           20px;
    align-items:   center;
    margin-bottom: 12px;
    flex-wrap:     wrap;
}
.stats-bar .s-label { color: rgba(255,255,255,0.55); font-size: 11px; margin-right: 2px; }
.stats-bar .s-value { color: #ffffff; font-weight: 500; }

/* ──────── Token 元数据 pill ──────── */
.token-meta {
    display:    flex;
    gap:        6px;
    flex-wrap:  wrap;
    margin-top: 10px;
}
.token-pill {
    background:    #fafafa;
    border:        1px solid #e5e5e5;
    border-radius: 9999px;
    padding:       2px 10px;
    font-size:     11px;
    color:         #737373;
    font-family:   ui-monospace, "SF Mono", Menlo, monospace;
}

/* ──────── 顶部导航 ──────── */
.nav-brand {
    font-size:      15px;
    font-weight:    600;
    color:          #000000;
    letter-spacing: -0.01em;
    padding:        6px 0;
    display:        inline-block;
}

/* ──────── 建议问题区 ──────── */
.suggestion-label {
    font-size:   14px;
    font-weight: 500;
    color:       #000000;
    margin:      28px 0 10px;
}
</style>
""",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Session State 初始化
# ═══════════════════════════════════════════════════════════════════════════════
def _load_system_prompt() -> str:
    """从文件加载系统提示词，文件不存在时返回内置默认值"""
    path = Path("prompts/system_prompt.txt")
    if path.exists():
        content = path.read_text(encoding="utf-8").strip()
        if content:
            return content
    # 内置后备默认提示词
    return (
        "你是一位友善、专业的宠物助手 🐾。"
        "你能回答关于猫、狗、兔、鱼、鸟等各种宠物的养护、健康、训练和饮食问题。"
        "回答简洁清晰，必要时使用 emoji 让对话更生动。"
        "如果问题超出宠物范畴，温和地引导用户回到宠物话题。"
    )


def init_session() -> None:
    """初始化所有 session_state 变量（仅首次运行时设置默认值）"""
    defaults: dict = {
        "messages":          [],                     # 对话历史 [{"role", "content", "_meta"?}]
        "total_in_tokens":   0,                      # 累计输入 token 数
        "total_out_tokens":  0,                      # 累计输出 token 数
        "system_prompt":     _load_system_prompt(),  # 当前系统提示词
        "hf_token":          "",                     # HF Token（可选，免费）
        "model":             DEFAULT_MODEL,          # 当前选中模型
        "pending_input":     None,                   # 建议问题点击后的待处理输入
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Dialog 组件（Streamlit ≥ 1.31 原生 overlay）
# ═══════════════════════════════════════════════════════════════════════════════
@st.dialog("✏️ 系统提示词", width="large")
def prompt_editor_dialog() -> None:
    """系统提示词编辑 overlay"""
    st.caption("修改后立即应用于后续对话，不影响已有历史记录。")
    new_prompt = st.text_area(
        "system_prompt_textarea",
        value=st.session_state.system_prompt,
        height=220,
        label_visibility="collapsed",
        placeholder="输入角色设定和行为规则...",
    )
    col_save, col_cancel = st.columns(2)
    with col_save:
        if st.button("💾 保存", type="primary", use_container_width=True):
            st.session_state.system_prompt = new_prompt.strip() or _load_system_prompt()
            st.rerun()
    with col_cancel:
        if st.button("取消", use_container_width=True):
            st.rerun()


@st.dialog("⚙️ 设置", width="large")
def settings_dialog() -> None:
    """模型选择 + HF Token 设置 overlay"""
    # ── HF Token ──
    st.markdown("#### 🤗 HuggingFace Token（可选）")
    st.caption(
        "**免费获取**：[注册 HuggingFace 账号](https://huggingface.co/join) → "
        "[Settings → Access Tokens](https://huggingface.co/settings/tokens) → 新建 Token。"
        "  \n添加后可提升每日 API 调用额度（默认匿名访问有较严格限速）。"
    )
    new_token = st.text_input(
        "hf_token_field",
        value=st.session_state.hf_token,
        type="password",
        placeholder="hf_xxxxxxxxxxxxxxxxxxxxxxxx",
        label_visibility="collapsed",
    )
    st.divider()

    # ── 模型选择 ──
    st.markdown("#### 🤖 选择模型")
    st.caption("所有模型通过 HuggingFace Serverless Inference API 免费调用，无需本地 GPU。")

    # 找到当前模型对应的显示名
    current_name = next(
        (k for k, v in MODELS.items() if v == st.session_state.model),
        list(MODELS.keys())[0],
    )
    selected_name = st.selectbox(
        "model_selectbox",
        options=list(MODELS.keys()),
        index=list(MODELS.keys()).index(current_name),
        label_visibility="collapsed",
    )

    if st.button("✅ 保存设置", type="primary", use_container_width=True):
        st.session_state.hf_token = new_token.strip()
        st.session_state.model = MODELS[selected_name]
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# 5. UI 渲染函数
# ═══════════════════════════════════════════════════════════════════════════════
def render_nav() -> None:
    """渲染顶部导航栏：品牌名 + 操作按钮"""
    col_brand, col_btns = st.columns([4, 3])

    with col_brand:
        st.markdown(
            '<span class="nav-brand">🐾 Pet Chat AI</span>',
            unsafe_allow_html=True,
        )

    with col_btns:
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("📝", help="编辑系统提示词", key="btn_prompt"):
                prompt_editor_dialog()
        with c2:
            if st.button("⚙️", help="模型 & Token 设置", key="btn_settings"):
                settings_dialog()
        with c3:
            if st.button("🗑️", help="清除对话历史", key="btn_clear"):
                st.session_state.messages         = []
                st.session_state.total_in_tokens  = 0
                st.session_state.total_out_tokens = 0
                st.rerun()

    st.divider()


def render_stats_bar() -> None:
    """渲染累计 token 统计（暗色条，仅有对话时显示）"""
    if not st.session_state.messages:
        return

    total = st.session_state.total_in_tokens + st.session_state.total_out_tokens
    st.markdown(
        f"""
        <div class="stats-bar">
          <span class="s-label">累计输入</span>
          <span class="s-value">{st.session_state.total_in_tokens:,} tokens</span>
          <span class="s-label">累计输出</span>
          <span class="s-value">{st.session_state.total_out_tokens:,} tokens</span>
          <span class="s-label">合计</span>
          <span class="s-value">{total:,} tokens</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome() -> None:
    """渲染欢迎屏幕（仅对话为空时显示）"""
    st.markdown(
        """
        <div class="hero">
            <span class="hero-icon">🐾</span>
            <p class="hero-title">你好，我是宠物小助手</p>
            <p class="hero-sub">
                关于猫咪、狗狗、兔兔、鱼儿……<br>
                任何宠物的疑问，我都来帮你解答。
            </p>
        </div>
        <p class="suggestion-label">💡 你可以问我：</p>
        """,
        unsafe_allow_html=True,
    )

    # 建议问题按钮（两列布局）
    suggestions = [
        "🐕 我的狗狗今天没有食欲，是怎么了？",
        "🐈 猫咪每天需要喝多少水？",
        "🐰 如何训练兔子使用固定的如厕区域？",
        "🐠 养金鱼需要注意哪些水质指标？",
    ]
    col_a, col_b = st.columns(2)
    for i, q in enumerate(suggestions):
        col = col_a if i % 2 == 0 else col_b
        with col:
            if st.button(q, key=f"suggestion_{i}", use_container_width=True):
                st.session_state.pending_input = q
                st.rerun()


def render_message_meta(meta: dict) -> None:
    """渲染单条消息的元数据：响应时间 + 本次 token 统计"""
    st.markdown(
        f"""
        <div class="token-meta">
            <span class="token-pill">⏱ {meta["elapsed"]:.2f}s</span>
            <span class="token-pill">📥 {meta["in_tokens"]} in</span>
            <span class="token-pill">📤 {meta["out_tokens"]} out</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_history() -> None:
    """渲染所有历史对话消息"""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # assistant 消息下方显示 token 元数据
            if msg["role"] == "assistant" and "_meta" in msg:
                render_message_meta(msg["_meta"])


# ═══════════════════════════════════════════════════════════════════════════════
# 6. 消息处理核心逻辑
# ═══════════════════════════════════════════════════════════════════════════════
def handle_input(user_input: str) -> None:
    """
    处理用户输入：构建消息 → 显示用户气泡 → 流式输出 AI 回复 → 保存结果

    参数：
        user_input: 用户输入的文本
    """
    # 构建发送给 LLM 的完整消息列表（system + 历史 + 当前输入）
    llm_messages = build_messages(
        history=st.session_state.messages,
        system_prompt=st.session_state.system_prompt,
        user_input=user_input,
    )

    # 估算本次输入 token 数
    in_tokens = sum(estimate_tokens(m["content"]) for m in llm_messages)

    # ── 显示用户消息 ──
    with st.chat_message("user"):
        st.markdown(user_input)

    # ── 流式显示 AI 回复 ──
    start_time = time.time()
    with st.chat_message("assistant"):
        response: str = st.write_stream(
            chat_stream(
                messages=llm_messages,
                model=st.session_state.model,
                hf_token=st.session_state.hf_token,
            )
        )
        elapsed    = time.time() - start_time
        out_tokens = estimate_tokens(response)

        # 在回复正文下方显示本次元数据
        render_message_meta({
            "elapsed":    elapsed,
            "in_tokens":  in_tokens,
            "out_tokens": out_tokens,
        })

    # ── 保存到 session_state ──
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.messages.append({
        "role":    "assistant",
        "content": response,
        "_meta": {
            "elapsed":    elapsed,
            "in_tokens":  in_tokens,
            "out_tokens": out_tokens,
        },
    })

    # 更新累计 token 统计
    st.session_state.total_in_tokens  += in_tokens
    st.session_state.total_out_tokens += out_tokens


# ═══════════════════════════════════════════════════════════════════════════════
# 7. 主入口
# ═══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    inject_css()
    init_session()

    # 顶部导航
    render_nav()

    # 累计统计条（有对话时才显示）
    render_stats_bar()

    # 对话区：有历史时展示消息，否则显示欢迎屏
    if st.session_state.messages:
        render_history()
    else:
        render_welcome()

    # 底部聊天输入框（Streamlit 自动固定在页面底部）
    user_input: str | None = st.chat_input(
        "问我关于宠物的任何问题... 🐾",
        key="chat_input",
    )

    # 优先处理建议问题点击（来自上一次 rerun 的 pending_input）
    if st.session_state.pending_input:
        user_input = st.session_state.pending_input
        st.session_state.pending_input = None

    # 有输入时处理
    if user_input and user_input.strip():
        handle_input(user_input.strip())


if __name__ == "__main__":
    main()
