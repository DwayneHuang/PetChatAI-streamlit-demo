"""
Pet Chat Agent
- 路由逻辑：混合并行路由 (Hybrid Multi-Tool Router)
  1. 第一级：正则匹配 (Fast Path) - 匹配确定性强指令 (如含特定城市的实时天气)
  2. 第二级：本地向量模型 Top-K 语义检索 (Semantic Path) - 处理口语化、泛化语义
  3. 支持动态从 ragtool 获取最新知识库主题作为 examples
  4. 支持一句话并行触发并执行多个工具 (多线程并发执行)
  5. 机制 A：只在工具被真正调用且返回有效结果 (used==True) 时注入数据
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from sentence_transformers import SentenceTransformer

# 从本地模块导入真正的工具函数
from src.tools.rag_tool import rag_search
from src.tools.weather_tool import get_weather


# ==============================================================================
# 0. 超参数集中配置区
# ==============================================================================

# 本地轻量级向量模型
EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-zh-v1.5"

# 向量匹配超参数
VECTOR_TOP_K: int = 3                # 向量检索时计算的前 K 个最相似例句
SIMILARITY_THRESHOLD: float = 0.55   # 相似度阈值（低于此分数判定不触发该工具）


# ==============================================================================
# 1. 工具注册表与动态语义例句索引构建
# ==============================================================================

TOOL_REGISTRY: dict[str, dict] = {}


def register_tool(
    name: str,
    func: Callable,
    description: str,
    examples: Union[list[str], Callable[[], list[str]]], # 支持直接传 List 或动态 Callable
    parameters: dict | None = None,
) -> None:
    """注册工具，支持传入静态 examples 列表或动态获取 examples 的回调函数"""
    TOOL_REGISTRY[name] = {
        "func": func,
        "description": description,
        "examples": examples,
        "parameters": parameters or {},
    }


# 🔑 1. 动态注册 RAG 知识库检索工具 (示例从 rag_search 内部动态获取)
def _get_dynamic_rag_examples() -> list[str]:
    """动态调用 RAG 工具暴露的主题/摘要接口，退路机制保障安全"""
    if hasattr(rag_search, "get_topics") and callable(rag_search.get_topics):
        try:
            topics = rag_search.get_topics()
            if topics:
                return topics
        except Exception:
            pass
    # 静态兜底默认例句
    return [
        "带猫咪坐飞机需要什么手续",
        "想带狗子出去旅游怎么准备",
        "有没有宠物可以入住的民宿酒店",
        "带宠物坐高铁需要办检疫证明吗",
        "携宠自驾游路线推荐",
    ]


register_tool(
    "ragtool",
    rag_search,
    "宠物旅游知识库检索。只在问题涉及宠物旅行、宠物友好酒店/交通/景点、携宠出行规则等知识库主题时调用。",
    examples=_get_dynamic_rag_examples,  # 动态调取
    parameters={"type": "object", "properties": {"query": {"type": "string"}}},
)

# 注册 天气工具及语义例句
register_tool(
    "weathertool",
    get_weather,
    "查询指定城市当前天气。只在用户明确询问某城市天气/气温/降雨等实时天气信息时调用。",
    examples=[
        "今天天气怎么样",
        "明天会下雨吗",
        "北京的气温是多少",
        "上海现在多少度",
        "出门需要带伞吗",
        "成都这周末天气好吗",
    ],
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)


def call_tool(name: str, **kwargs) -> Any:
    """安全执行注册工具"""
    if name not in TOOL_REGISTRY:
        raise ValueError(f"工具 '{name}' 未注册")
    return TOOL_REGISTRY[name]["func"](**kwargs)


class VectorRouter:
    """本地小向量模型路由计算器（支持动态加载 Examples）"""

    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)
        self.example_texts: list[str] = []
        self.example_tools: list[str] = []

        # 收集所有工具的例句与工具名称映射（解析动态 examples）
        for tool_name, tool_info in TOOL_REGISTRY.items():
            raw_examples = tool_info["examples"]
            # 判断是否为动态回调函数
            if callable(raw_examples):
                try:
                    examples_list = raw_examples()
                except Exception as e:
                    print(f"⚠️ 工具 '{tool_name}' 动态获取 examples 失败: {e}")
                    examples_list = []
            else:
                examples_list = raw_examples

            for example in examples_list:
                self.example_texts.append(example)
                self.example_tools.append(tool_name)

        # 编码并归一化向量索引，方便快速计算 Cosine 相似度
        if self.example_texts:
            self.example_embeddings = self.model.encode(
                self.example_texts, normalize_embeddings=True
            )

    def match_multi(
        self, user_input: str, top_k: int, threshold: float
    ) -> list[tuple[str, float]]:
        """
        计算用户输入与语义例句库的余弦相似度，
        返回所有达到阈值 (threshold) 的去重候选工具列表 [(tool_name, max_score), ...]
        """
        if not self.example_texts:
            return []

        query_vec = self.model.encode([user_input], normalize_embeddings=True)[0]
        scores = np.dot(self.example_embeddings, query_vec)

        # 选取 Top-K 索引
        top_indices = np.argsort(scores)[::-1][:top_k]

        candidate_tools: dict[str, float] = {}
        for idx in top_indices:
            score = float(scores[idx])
            tool_name = self.example_tools[idx]
            if score >= threshold:
                # 若同一工具匹配到多个高分例句，保留最高分
                if tool_name not in candidate_tools or score > candidate_tools[tool_name]:
                    candidate_tools[tool_name] = score

        return [(t, s) for t, s in candidate_tools.items()]


# 全局实例化向量路由器
vector_router = VectorRouter(EMBEDDING_MODEL_NAME)


# ==============================================================================
# 2. 意图正则与实体提取 (混合路由第一级)
# ==============================================================================

_WEATHER_RE = re.compile(
    r"(天气|气温|温度|下雨|降雨|晴天|阴天|雷雨|湿度|风速|"
    r"forecast|weather|temperature|rain)",
    re.I,
)


def _extract_city(text: str) -> str | None:
    """抽取文本中的城市名称"""
    patterns = [
        r"([\u4e00-\u9fff]{2,12})(?:的)?(?:天气|气温|温度|下雨)",
        r"(?:weather|temperature|forecast).{0,10}?(?:in|for)\s+([A-Za-z][A-Za-z .'-]{1,40})",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.I)
        if m:
            return m.group(1).strip()

    m = re.search(r"([\u4e00-\u9fff]{2,12})(?:市|县|区)", text)
    if m and _WEATHER_RE.search(text):
        return m.group(0)

    m = re.search(r"\b(?:in|for)\s+([A-Za-z][A-Za-z .'-]{1,40})", text, re.I)
    return m.group(1).strip() if m else None


# ==============================================================================
# 3. 混合并行路由核心逻辑
# ==============================================================================

def route_tools(user_input: str) -> list[tuple[str, dict[str, Any]]]:
    """
    混合并行路由机制：
    1. 搜集候选：第一级(正则匹配) + 第二级(向量语义 Top-K 匹配)，合并所有潜在命中的工具。
    2. 多工具并发执行：使用 ThreadPoolExecutor 异步并发运行工具。
    3. 机制 A 过滤：过滤抛出异常或内部判定 used == False 的工具，确保只注入强相关且有效的结果。
    """
    pending_tasks: dict[str, dict[str, Any]] = {}  # {tool_name: kwargs}

    # ---------------- 1. 第一级：正则极速路由 ----------------
    if _WEATHER_RE.search(user_input):
        city = _extract_city(user_input)
        if city:
            pending_tasks["weathertool"] = {"city": city}

    # ---------------- 2. 第二级：向量 Top-K 语义路由 ----------------
    matched_candidates = vector_router.match_multi(
        user_input, top_k=VECTOR_TOP_K, threshold=SIMILARITY_THRESHOLD
    )

    for tool_name, score in matched_candidates:
        if tool_name == "weathertool" and "weathertool" not in pending_tasks:
            city = _extract_city(user_input)
            if city:
                pending_tasks["weathertool"] = {"city": city}
        elif tool_name == "ragtool" and "ragtool" not in pending_tasks:
            pending_tasks["ragtool"] = {"query": user_input}

    if not pending_tasks:
        return []

    # ---------------- 3. 多工具并行并发调用 ----------------
    executed_results: list[tuple[str, dict[str, Any]]] = []

    def _execute_single_tool(t_name: str, kwargs: dict) -> tuple[str, dict[str, Any]]:
        try:
            res = call_tool(t_name, **kwargs)
            return t_name, res
        except Exception as exc:
            return t_name, {"used": False, "error": str(exc)}

    # 使用线程池并发执行所有被选中的工具
    with ThreadPoolExecutor(max_workers=len(pending_tasks)) as executor:
        futures = [
            executor.submit(_execute_single_tool, t_name, kwargs)
            for t_name, kwargs in pending_tasks.items()
        ]
        for future in as_completed(futures):
            t_name, result = future.result()
            
            # 🔑 机制 A：严格拦截与过滤
            # 只有当工具内部处理完并确定返回 used == True 时，才放入有效结果集
            if isinstance(result, dict) and result.get("used") is True:
                executed_results.append((t_name, result))

    return executed_results


# ==============================================================================
# 4. Prompt 与 消息构建逻辑 (给 app.py 调用)
# ==============================================================================

def _append_tool_hints(system_prompt: str) -> str:
    if not TOOL_REGISTRY:
        return system_prompt

    hints = "\n\n---\n可用工具：\n"
    for name, info in TOOL_REGISTRY.items():
        hints += f"- {name}: {info['description']}\n"
    hints += (
        "规则：只有真正调用工具时才声称调用工具。"
        "RAG 调用后必须引用返回的 Source；不得用模型记忆替代知识库事实。"
        "天气调用后必须注明天气工具和 Open-Meteo 来源。\n---"
    )
    return system_prompt + hints


def build_messages(
    history: list[dict],
    system_prompt: str,
    user_input: str,
    active_tools_results: list[tuple[str, dict[str, Any]]] | None = None,
) -> list[dict]:
    """支持接收多工具并行调用的有效结果列表并拼接 Prompt"""
    effective_prompt = _append_tool_hints(system_prompt)

    if active_tools_results:
        for tool_name, tool_result in active_tools_results:
            if tool_name == "ragtool":
                sources = ", ".join(tool_result.get("sources", []))
                effective_prompt += (
                    "\n\n【本轮已调用 ragtool】\n"
                    f"知识库来源：{sources}\n"
                    "只根据下面检索到的知识回答相关事实；如果资料不足，明确说资料中没有找到。\n"
                    f"{tool_result.get('context', '')}"
                )

            elif tool_name == "weathertool":
                effective_prompt += (
                    "\n\n【本轮已调用 weathertool】\n"
                    "天气是实时工具结果，不要自行编造或覆盖工具数据。\n"
                    f"{tool_result}"
                )

    messages: list[dict] = [{"role": "system", "content": effective_prompt}]

    for msg in history:
        if msg.get("role") in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": user_input})
    return messages


# ==============================================================================
# 5. 前端/界面展示格式化 (给 app.py / 前端 调用)
# ==============================================================================

# src/agent.py

def format_tool_notes(active_tools_results: list[tuple[str, dict[str, Any]]] | None) -> str:
    """格式化多工具调用的前端展示卡片/提示标签"""
    if not active_tools_results:
        return ""

    notes = []
    for tool_name, result in active_tools_results:
        if tool_name == "ragtool":
            sources_list = result.get("sources", [])
            sources_str = ", ".join(sources_list) if sources_list else "知识库文档"
            # 格式化为漂亮的 Callout 提示框形式
            notes.append(f"🔍 已调用 rag_tool  `{sources_str}`")

        elif tool_name == "weathertool":
            city = result.get("city", "未知城市")
            source = result.get("source", "Open-Meteo")
            notes.append(f"🌤️ 已调用 weather_tool `{city}` (数据来源: {source})")

    return "\n\n".join(notes)