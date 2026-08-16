AI 聊天 Agent
请直接开发一个真实可运行、可部署到 Streamlit Community Cloud 的 AI Demo。

1. 使用 Streamlit 做一个简洁、现代、轻量的宠物主题 UI，使用tailwind格式。
页面只需要：
主页面就是 Chatbox：
- 用户 / AI 对话
- 支持多轮对话
- AI 流式输出（如果当前 LLM 支持）
- 显示本次回答 Token Usage
- 显示累计 Token Usage
- 显示响应时间
- 底部固定输入框+清除历史按钮

2. Chat Agent
实现自然语言 Agent，保留后期增加function calling的功能

3. LLM
不要要求用户必须配置付费 API 才能运行。
默认优先选择适合 Streamlit Community Cloud CPU / RAM 的轻量大模型
- 不使用 GPU / CUDA
- 不加载大型模型
- 不重复初始化模型
- 使用 st.cache_resource
- 数据处理使用 st.cache_data
- 优先降低 RAM、启动时间和 Token 消耗

4. 真实可微调的System Prompt：
- 默认提供一份简洁 Prompt
- UI 是点击 overlay 可以查看和编辑
- 修改后立即用于新的对话

5. 代码要求
- 真实可运行
- 可以直接 streamlit run app.py
- 可以直接部署 Streamlit Community Cloud
- Python 新手可读
- 必要位置添加中文注释
- 模块清晰
- 避免重复代码
- 避免无意义抽象
- 不写伪代码
- 不硬编码 API Key
- 不硬编码用户数据
- Error Handling 关键功能都有异常处理

6. 项目结构
尽量保持简单：
project/ 
├── app.py 
├── requirements.txt 
├── README.md 
├── .gitignore
├── prompts/ 
│ └── system_prompt.txt
└── src/ 
  ├── llm.py 
  └── agent.py
