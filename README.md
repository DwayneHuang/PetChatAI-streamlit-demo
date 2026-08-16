# 🐾 Pet Chat AI

> 宠物主题 AI 聊天助手，基于 HuggingFace 免费开源模型，UI 风格参考 Ollama 极简黑白设计系统。

## 功能特性

- 🤖 **多轮对话** — 保持完整上下文记忆
- ⚡ **流式输出** — 逐字显示 AI 回复，无需等待
- 📊 **Token 统计** — 显示每次响应时间、输入/输出 token 数及累计用量
- ✏️ **System Prompt 编辑** — 点击 📝 按钮弹出 overlay 实时修改
- 🔀 **模型切换** — 支持多个免费 HF 模型
- 🗑️ **清除历史** — 一键清空对话
- 🆓 **无需付费 API** — 使用 HuggingFace 免费开源模型

## 快速启动

```bash
# 安装依赖
pip install -r requirements.txt

# 运行
streamlit run app.py
```

## 获取免费 HF Token（可选，提升限速）

1. 访问 [huggingface.co/join](https://huggingface.co/join) 免费注册
2. 进入 [Settings → Access Tokens](https://huggingface.co/settings/tokens)
3. 创建一个 `read` 权限 Token
4. 点击 App 右上角 ⚙️，将 Token 粘贴进去

> 不添加 Token 也可以使用，只是匿名访问有更严格的限速。

## 部署到 Streamlit Community Cloud

1. Fork 或上传到你的 GitHub 仓库
2. 访问 [share.streamlit.io](https://share.streamlit.io)
3. 连接仓库 → 选择 `app.py` → Deploy
4. （可选）在 Streamlit Secrets 中添加 HF Token：
   ```toml
   # .streamlit/secrets.toml（本地调试用，不要提交到 Git）
   HF_TOKEN = "hf_xxxxxxxxxxxx"
   ```

## 项目结构

```
.
├── app.py                  # Streamlit 主入口
├── requirements.txt        # 依赖（streamlit + huggingface-hub）
├── prompts/
│   └── system_prompt.txt   # 宠物主题默认 System Prompt
└── src/
    ├── __init__.py
    ├── llm.py              # LLM 调用 + 流式输出
    └── agent.py            # Agent 消息管理（含 function calling 预留接口）
```

## 扩展：添加 Function Calling 工具

在 `src/agent.py` 中使用 `register_tool()` 注册自定义工具：

```python
from src.agent import register_tool

def search_vet_clinic(city: str) -> str:
    # 实现宠物医院查询逻辑
    return f"已为你找到 {city} 附近的宠物医院..."

register_tool(
    name="search_vet_clinic",
    func=search_vet_clinic,
    description="根据城市名称查询附近的宠物医院",
)
```

## 可用模型

| 显示名 | 模型 ID | 特点 |
|--------|---------|------|
| Qwen2.5-7B 💬 (推荐) | `Qwen/Qwen2.5-7B-Instruct` | 综合能力强，中文优秀 |
| Mistral-7B ⚡ | `mistralai/Mistral-7B-Instruct-v0.3` | 速度快，英文强 |
| Zephyr-7B 🔬 | `HuggingFaceH4/zephyr-7b-beta` | 对话友好 |
| Qwen2.5-1.5B 🪶 | `Qwen/Qwen2.5-1.5B-Instruct` | 超轻量，响应极快 |
