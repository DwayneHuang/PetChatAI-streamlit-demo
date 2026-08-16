# app.py
"""🐾 Pet Chat AI — Streamlit app with RAG + Weather tools (Pure Native CSS Edition)."""

import time                                           # 导入时间模块用于计算 LLM 响应耗时
from pathlib import Path                              # 导入 Path 用于处理文件路径
import streamlit as st                                # 导入 Streamlit 主框架

# 从项目本地模块中导入必要的 LLM 交互与 Agent 路由工具
from src.agent import build_messages, format_tool_notes, route_tools
from src.llm import DEFAULT_MODEL, MODELS, chat_stream, estimate_tokens

# 1. 页面基础配置：浅色模式、居中布局、隐藏默认侧边栏
st.set_page_config(
    page_title="Pet Chat AI",                         # 浏览器标签页标题
    page_icon="🐾",                                    # 浏览器标签页图标
    layout="centered",                                # 页面主内容居中显示
    initial_sidebar_state="collapsed",                # 初始折叠侧边栏
)


def inject_custom_css() -> None:
    """
    【🎨 全局样式配置中心】
    精准修复 st.chat_input 首次加载错位问题，保持输入框与按钮完美的水平并排及底部固定效果。
    """
    st.markdown(
        """
        <style>
        /* ==========================================
           1. 💡 自定义变量 (在这里修改颜色/字号/圆角)
           ========================================== */
        :root {
            /* 页面与卡片配色 */
            --bg-main: #ffffff;             /* 整体页面背景色 */
            --bg-card-dark: #171717;        /* 黑底卡片背景色 (如 Token 统计条) */
            --bg-capsule: #f5f5f5;          /* 统计胶囊背景色 */
            --border-color: #e5e5e5;        /* 通用灰色边框颜色 */
            
            /* 文字颜色 */
            --text-primary: #171717;        /* 主要文字颜色 */
            --text-muted: #737373;          /* 次要/灰字颜色 */
            --text-light: #ffffff;          /* 亮色/白字颜色 */
            
            /* 圆角大小 */
            --radius-btn: 9999px;           /* 按钮圆角 (9999px 为全胶囊圆角) */
            --radius-card: 16px;            /* 对话框与卡片圆角 */
            
            /* 字体大小 */
            --size-hero-emoji: 56px;        /* 首页大图标大小 */
            --size-hero-title: 28px;        /* 首页大标题字号 */
            --size-hero-desc: 15px;         /* 首页副标题字号 */
            --size-stats: 12px;             /* Token 统计条字号 */
            --size-meta: 11px;              /* 消息卡片下方耗时小胶囊字号 */
        }

        /* ==========================================
           2. 页面基础根节点样式适配
           ========================================== */
        html, body, .stApp {
            background-color: var(--bg-main) !important;       /* 强行设置应用底色为白色 */
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important; /* 使用系统默认优雅字体 */
            color: var(--text-primary) !important;             /* 设置全局默认文本颜色 */
        }
        
        /* 隐藏 Streamlit 默认顶栏、页脚及工具栏 */
        #MainMenu, footer, .stDecoration { display: none !important; }                     /* 隐藏主菜单与页脚 */
        header[data-testid="stHeader"] { background: transparent !important; height: 0 !important; } /* 清空顶栏高度 */
        [data-testid="stToolbar"] { display: none !important; }                           /* 隐藏悬浮工具栏 */
        
        /* 页面居中与容器最大宽度限制 */
        .stApp [data-testid="stMainBlockContainer"],
        .main .block-container 
        div[class*="block-container"] {
            max-width: 750px !important;
            padding-top: 10px !important;
            padding-left: 20px !important;
            padding-right: 20px !important;
            padding-bottom: 100px !important;
            margin: 0 auto !important;
        }

        /* ==========================================
           3. 自定义 HTML 组件样式类 (卡片/首页/胶囊)
           ========================================== */
        /* 顶部 Logo 样式 */
        .brand-logo {
            font-size: 18px; font-weight: 600; color: var(--text-primary);
            padding: 6px 0; display: inline-block;
        }

        /* Token 统计栏卡片 */
        .stats-card {
            background-color: var(--bg-card-dark); color: var(--text-light);
            border-radius: var(--radius-card); padding: 12px 16px;
            font-size: var(--size-stats); display: flex; flex-wrap: wrap; gap: 16px; align-items: center; margin-bottom: 12px;
        }
        .stats-label { color: #a3a3a3; font-size: 11px; }
        .stats-val { font-weight: 500; }

        /* 首页 Hero 欢迎区域 */
        .welcome-hero { text-align: center; padding: 24px 24px 24px 24px; }
        .welcome-emoji { font-size: var(--size-hero-emoji); display: block; margin-bottom: 16px; line-height: 1; }
        .welcome-title { font-size: var(--size-hero-title); font-weight: 600; margin-bottom: 12px; color: var(--text-primary); }
        .welcome-desc { font-size: var(--size-hero-desc); color: var(--text-muted); line-height: 1.6; }
        .suggestion-header { font-size: 14px; font-weight: 600; margin: 16px 0 12px 0; color: var(--text-primary); }

        /* 耗时与 Token 小胶囊 */
        .meta-container { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; margin-bottom: 10px;}
        .meta-pill {
            background-color: var(--bg-capsule); border: 1px solid var(--border-color);
            border-radius: 9999px; padding: 2px 10px; font-size: var(--size-meta);
            color: var(--text-muted); font-family: monospace;
        }

        /* 对话气泡卡片化 */
        [data-testid="stChatMessage"] {
            background-color: var(--bg-main) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: var(--radius-card) !important;
            padding: 18px !important; margin-bottom: 10px !important; box-shadow: none !important;
        }
        
        /* =============================================================
           4. ⚡ 底部原生 st.chat_input 定位与屏幕随动自适应修正
           ============================================================= */

        /* 1) 底部固定定位父容器：保持透明背景并精准限制最大宽度 */
        [data-testid="stBottom"] {
            background-color: transparent !important;
            padding: 0 16px 16px 16px !important;
        }
        [data-testid="stBottom"] > div {
            background-color: transparent !important;
            max-width: 800px !important;
            margin: 0 auto !important;
        }

        /* 2) 聊天输入框主体：充满父容器 */
        [data-testid="stChatInput"] {
            max-width: 100% !important;
            width: 100% !important;
            margin: 0 !important;
            padding: 0 !important;
            background-color: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }

        /* 3) 内部控制容器：统一边框与背景 */
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] form,
        [data-testid="stChatInput"] [data-testid="stChatInputContainer"] {
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            width: 100% !important;
            background-color: #fafafa !important;
            border: 1px solid var(--border-color) !important;
            border-radius: var(--radius-btn) !important;
            padding: 4px 8px 4px 16px !important;
            box-shadow: 0 2px 10px rgba(0,0,0,0.03) !important;
            transition: all 0.2s ease !important;
        }

        /* 4) 聚焦激活状态 */
        [data-testid="stChatInput"]:focus-within > div,
        [data-testid="stChatInput"]:focus-within form,
        [data-testid="stChatInput"]:focus-within [data-testid="stChatInputContainer"] {
            border-color: var(--text-primary) !important;
            background-color: #ffffff !important;
            box-shadow: 0 4px 16px rgba(0,0,0,0.08) !important;
        }

        /* 5) 文本输入区域 */
        [data-testid="stChatInput"] textarea {
            flex: 1 1 auto !important;
            background: transparent !important;
            border: none !important;
            outline: none !important;
            box-shadow: none !important;
            color: var(--text-primary) !important;
            padding: 8px 0 !important;
            resize: none !important;
        }

        /* 6) 右侧发送按钮 */
        [data-testid="stChatInput"] button {
            flex: 0 0 auto !important;
            border-radius: var(--radius-btn) !important;
            background-color: var(--text-primary) !important;
            color: var(--text-light) !important;
            border: none !important;
            margin-left: 8px !important;
            transition: opacity 0.2s ease !important;
        }

        [data-testid="stChatInput"] button:hover {
            opacity: 0.85 !important;
            cursor: pointer !important;
        }
        
        .stButton>button {
            border-radius: var(--radius-btn) !important;
            border: 1px solid var(--border-color) !important;
        }
        
        /* 全局通用按钮圆角微调 */
        .stButton>button {
            border-radius: var(--radius-btn) !important;          /* 胶囊圆角 */
            border: 1px solid var(--border-color) !important;    /* 灰边框 */
        }
        </style>
        """,
        unsafe_allow_html=True,                                   # 允许渲染自定义 HTML/CSS
    )


def _load_system_prompt() -> str:
    """加载本地系统提示词文件，若文件不存在则使用默认兜底 Prompt"""
    path = Path("prompts/system_prompt.txt")                      # 定义提示词文件路径
    if path.exists():                                            # 判断文件是否存在
        text = path.read_text(encoding="utf-8").strip()          # 读取文件文本并去除首尾空格
        if text:                                                 # 如果文本非空
            return text                                          # 返回读取到的提示词内容
    # 文件不存在或内容为空时返回默认兜底提示词
    return (
        "你是一位友善、专业的宠物助手 🐾。"
        "回答宠物养护、旅行、天气等问题。"
        "当系统提供工具结果时，严格基于工具结果回答。"
        "回答简洁清晰。"
    )


def init_session() -> None:
    """初始化 Streamlit session_state 状态数据字典"""
    defaults = {
        "messages": [],                                           # 存储历史聊天记录列表
        "total_in_tokens": 0,                                     # 累计输入 Token 计数器
        "total_out_tokens": 0,                                    # 累计输出 Token 计数器
        "system_prompt": _load_system_prompt(),                   # 系统提示词内容
        "hf_token": "",                                           # HuggingFace 访问 Token
        "model": DEFAULT_MODEL,                                   # 默认选中的 LLM 模型名称
        "pending_input": None,                                    # 快捷推荐项的临时输入缓存
    }
    # 循环赋值不存在的状态键
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.dialog("✏️ 系统提示词", width="large")
def prompt_editor_dialog() -> None:
    """弹出式系统提示词编辑器对话框"""
    new_prompt = st.text_area(                                    # 渲染多行文本编辑框
        "system_prompt_textarea",
        value=st.session_state.system_prompt,
        height=220,
        label_visibility="collapsed",                             # 隐藏输入框标签
    )
    c1, c2 = st.columns(2)                                        # 创建两列按钮
    with c1:
        if st.button("💾 保存", type="primary", use_container_width=True): # 保存按钮
            st.session_state.system_prompt = new_prompt.strip() or _load_system_prompt() # 保存更新
            st.rerun()                                            # 重新渲染页面
    with c2:
        if st.button("取消", use_container_width=True):            # 取消按钮
            st.rerun()                                            # 关闭弹窗并重绘


@st.dialog("设置", width="large")
def settings_dialog() -> None:
    """模型参数与 HuggingFace Token 设置弹窗"""
    st.markdown("#### HuggingFace Token")                          # 渲染三级标题
    st.caption(                                                   # 渲染说明文字与跳转链接
        "**免费获取**：[注册 HuggingFace 账号](https://huggingface.co/join) → "
        "[Settings → Access Tokens](https://huggingface.co/settings/tokens) → 新建 Token。"
    )
    token = st.text_input(                                        # 渲染密码输入框
        "hf_token_field",
        value=st.session_state.hf_token,
        type="password",
        placeholder="hf_xxxxxxxxxxxxxxxxxxxxxxxx",
        label_visibility="collapsed",
    )
    st.markdown("#### 选择模型")                                    # 模型选择标题
    st.caption("所有模型通过 HuggingFace Serverless Inference API 免费调用，无需本地 GPU。")
    
    # 查找当前在下拉框中的模型名称
    current_name = next(
        (k for k, v in MODELS.items() if v == st.session_state.model),
        list(MODELS.keys())[0],
    )
    selected = st.selectbox(                                      # 下拉选择框
        "model_selectbox",
        options=list(MODELS.keys()),
        index=list(MODELS.keys()).index(current_name),
        label_visibility="collapsed",
    )
    if st.button("✅ 保存设置", type="primary", use_container_width=True): # 保存设置按钮
        st.session_state.hf_token = token.strip()                  # 更新 Token
        st.session_state.model = MODELS[selected]                  # 更新模型选择
        st.rerun()                                                 # 重新加载页面


def render_nav() -> None:
    """渲染页面顶部导航栏"""
    st.html("<hr style='margin: 0px; border: none; border-top: 1px solid #ccc;'>")
    c_brand, c_btns = st.columns([9, 3])                          # 按 9:3 比例分配顶部栏空间
    with c_brand:
        st.markdown(                                              # 渲染左侧应用 Logo
            '<span class="brand-logo">🐾 Pet Chat AI</span>',
            unsafe_allow_html=True,
        )
    with c_btns:
        c1, c2, c3 = st.columns(3)                                # 右侧划分 3 个功能图标按钮
        with c1:
            if st.button("📝", help="编辑系统提示词", key="btn_prompt"): # 编辑提示词按钮
                prompt_editor_dialog()
        with c2:
            if st.button("⚙️", help="模型 & Token 设置", key="btn_settings"): # 设置按钮
                settings_dialog()
        with c3:
            if st.button("🗑️", help="清除对话历史", key="btn_clear"):   # 清空对话按钮
                st.session_state.messages = []                    # 清空消息历史
                st.session_state.total_in_tokens = 0              # 重置输入 Token 计数
                st.session_state.total_out_tokens = 0             # 重置输出 Token 计数
                st.rerun()
    st.html("<hr style='margin: 0px; border: none; border-top: 1px solid #ccc;'>")
    #st.divider()                                                  # 渲染顶部分割线


def render_stats_bar() -> None:
    """渲染 Token 消耗统计条卡片"""
    if not st.session_state.messages:                             # 没有聊天记录时不展示
        return
    total = st.session_state.total_in_tokens + st.session_state.total_out_tokens # 计算总 Token
    st.markdown(                                                  # 渲染 HTML 统计条卡片
        f"""
        <div class="stats-card">
          <span class="stats-label">累计输入</span>
          <span class="stats-val">{st.session_state.total_in_tokens:,} tokens</span>
          <span class="stats-label">累计输出</span>
          <span class="stats-val">{st.session_state.total_out_tokens:,} tokens</span>
          <span class="stats-label">合计</span>
          <span class="stats-val">{total:,} tokens</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome() -> None:
    """渲染无历史记录时的首页 Hero 引导卡片"""
    st.markdown(                                                  # 渲染首页居中标语
        """
        <div class="welcome-hero">
            <span class="welcome-emoji">🐾</span>
            <p class="welcome-title">你好，我是宠物小助手</p>
            <p class="welcome-desc">关于任何宠物的疑问，我都来帮你解答。</p>
        </div>
        <p class="suggestion-header">💡 你可以问我：</p>
        """,
        unsafe_allow_html=True,
    )
    # 推荐的快捷点击问题列表
    suggestions = [
        "🐕 我的狗狗今天没有食欲，是怎么了？",
        "🐈 猫咪每天需要喝多少水？",
        "🐰 如何训练兔子使用固定的如厕区域？",
        "✈️ 带狗坐飞机需要注意什么？上海天气如何？",
    ]
    a, b = st.columns(2)                                           # 两列布局渲染推荐按钮
    for i, question in enumerate(suggestions):
        with (a if i % 2 == 0 else b):
            if st.button(question, key=f"suggestion_{i}", use_container_width=True): # 点击推荐问题
                st.session_state.pending_input = question         # 将点击的问题填入待发送缓存
                st.rerun()                                        # 刷新页面直接触发回答
    st.markdown("")

def render_message_meta(meta: dict) -> None:
    """渲染每条回答下方的响应耗时与 Token 小胶囊"""
    st.markdown(                                                  # 渲染小胶囊 HTML 节点
        f"""
        <div class="meta-container">
          <span class="meta-pill">⏲️ {meta["elapsed"]:.2f}s</span>
          <span class="meta-pill">📥 {meta["in_tokens"]} in</span>
          <span class="meta-pill">📤 {meta["out_tokens"]} out</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_history() -> None:
    """循环渲染并展示 session_state 中的历史对话记录"""
    for msg in st.session_state.messages:                          # 遍历聊天历史
        with st.chat_message(msg["role"]):                         # 渲染 Streamlit 对应角色的聊天气泡
            st.markdown(msg["content"])                            # 渲染消息正文
            if msg["role"] == "assistant" and "_meta" in msg:      # 如果是助手的回答，渲染耗时胶囊
                render_message_meta(msg["_meta"])


def handle_input(user_input: str) -> None:
    """处理用户发送消息、多工具并发路由、流式生成回答的核心业务逻辑"""
    
    # 1. 路由检测：触发并并发执行必要的工具（如 RAG 检索或天气查询）
    active_tools_results = route_tools(user_input)

    # 2. 构建包含 System Prompt、历史上下文和工具结果的完整 Prompt 消息序列
    llm_messages = build_messages(
        history=st.session_state.messages,
        system_prompt=st.session_state.system_prompt,
        user_input=user_input,
        active_tools_results=active_tools_results,
    )

    # 计算本次输入的 Token 总数
    in_tokens = sum(estimate_tokens(m["content"]) for m in llm_messages)

    # 即时渲染用户发送的消息气泡
    with st.chat_message("user"):
        st.markdown(user_input)

    # 即时渲染助手正在回复的文本气泡
    with st.chat_message("assistant"):
        start = time.time()                                        # 记录起始时间

        # 流式打字输出 LLM 的回答内容
        response = st.write_stream(
            chat_stream(
                messages=llm_messages,
                model=st.session_state.model,
                hf_token=st.session_state.hf_token,
            )
        )

        # 格式化并渲染调用的工具数据源/参考卡片
        note = format_tool_notes(active_tools_results)
        if note:
            st.markdown("---")                                    # 渲染分割线
            st.markdown(note)                                     # 渲染参考资料信息

        # 统计耗时与生成的 Token 数量
        elapsed = time.time() - start                             # 计算总耗时
        out_tokens = estimate_tokens(response)                    # 计算输出 Token 数量

        # 展示统计胶囊
        render_message_meta(
            {"elapsed": elapsed, "in_tokens": in_tokens, "out_tokens": out_tokens}
        )

    # 将用户输入保存至 Session State
    st.session_state.messages.append({"role": "user", "content": user_input})

    # 将助手完整的回答（含工具引用）保存至 Session State
    full_assistant_content = f"{response}\n\n---\n\n{note}" if note else response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_assistant_content,
            "_meta": {
                "elapsed": elapsed,
                "in_tokens": in_tokens,
                "out_tokens": out_tokens,
            },
        }
    )
    # 更新全局 Token 累计计数
    st.session_state.total_in_tokens += in_tokens
    st.session_state.total_out_tokens += out_tokens

    # ✨【新增】更新完状态后重新运行一次页面，让顶部的 render_stats_bar() 立即感知并渲染
    st.rerun()

def main() -> None:
    """主程序流程控制入口"""
    inject_custom_css()                                           # 注入精细重构后的原生 CSS
    init_session()                                               # 初始化 Session 状态数据
    render_nav()                                                 # 渲染顶部导航栏
    
    # 根路由判定：有消息显示历史，无消息显示欢迎 Hero
    #if st.session_state.messages:
    #    render_history()                                         # 渲染历史气泡
    #else:
    #    render_welcome()                                         # 渲染欢迎界面
    
    # 方案 A：希望无论有没有历史，顶部都始终保留 Welcome 引导卡片（仅渲染历史）
    render_welcome()
    render_stats_bar()                                           # 渲染 Token 统计栏 放这里是为了调节显示位置
    if st.session_state.messages:
        render_history()

    # Streamlit 官方标准的底部固定聊天输入框控件
    user_input = st.chat_input("问我关于宠物的任何问题... 🐾", key="chat_input")

    # 如果有快捷问题的预选输入，优先使用缓存
    if st.session_state.pending_input:
        user_input = st.session_state.pending_input
        st.session_state.pending_input = None                    # 使用后清空缓存

    # 执行核心对话逻辑
    if user_input and user_input.strip():
        handle_input(user_input.strip())                         # 调用对话处理逻辑


if __name__ == "__main__":
    main()                                                       # 程序运行主入口