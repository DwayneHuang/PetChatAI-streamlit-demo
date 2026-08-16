"""
================================================================================
Pet Travel RAG Tool
Pipeline:
Knowledge Base -> Markdown Parse -> Chunk -> Tokenize -> Embedding -> Vector Store -> Retrieval

Place .md/.markdown files under src/knowledge_base/.
The tool returns retrieved context plus mandatory source names.
================================================================================
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import re
import numpy as np
from sentence_transformers import SentenceTransformer

# ==============================================================================
# 🎛️ RAG Hyperparameters & Global Settings
# ==============================================================================

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
KNOWLEDGE_BASE_DIR: Path = PROJECT_ROOT / "src" / "knowledge_base"

CHUNK_SIZE: int = 200                             # 每个 Chunk 的目标字符数
CHUNK_OVERLAP: int = 10                           # Chunk 之间的重叠字符数

EMBEDDING_MODEL_NAME: str = "shibing624/text2vec-base-chinese" 

TOP_K: int = 3                                    # 每次检索返回的最相似 Chunk 数量
SIMILARITY_THRESHOLD: float = 0.45                # 相似度门槛（Cosine Similarity 低于此值过滤）


# ==============================================================================
# 数据结构定义
# ==============================================================================

@dataclass
class DocumentChunk:
    chunk_id: str         # Chunk 唯一标识
    source_file: str      # 来源文件名
    content: str          # 切片后的实际文本内容
    embedding: Optional[np.ndarray] = None


# ==============================================================================
# RAG Tool Core Engine
# ==============================================================================

class PetTravelRAGTool:
    def __init__(
        self, 
        kb_dir: Path = KNOWLEDGE_BASE_DIR,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        model_name: str = EMBEDDING_MODEL_NAME,
        top_k: int = TOP_K,
        threshold: float = SIMILARITY_THRESHOLD
    ):
        self.kb_dir = Path(kb_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.threshold = threshold
        
        print(f"[RAG Init] Loading embedding model: {model_name}...")
        self.encoder = SentenceTransformer(model_name)
        self.vector_store: List[DocumentChunk] = []
        
        self.build_index()

    def _parse_and_chunk_markdown(self, filepath: Path) -> List[DocumentChunk]:
        """读取解析 Markdown 文件，修正尾部小切片死循环 bug"""
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        text = re.sub(r'\n{3,}', '\n\n', text).strip()
        chunks = []
        source_name = filepath.name
        start = 0
        chunk_idx = 0

        while start < len(text):
            # 🔑【BUG 修复】如果剩余文本长度 <= CHUNK_SIZE，直接将剩余部分作为最后一个 Chunk 并结束
            if len(text) - start <= self.chunk_size:
                chunk_text = text[start:].strip()
                if chunk_text:
                    chunks.append(DocumentChunk(
                        chunk_id=f"{source_name}_chunk_{chunk_idx}",
                        source_file=source_name,
                        content=chunk_text
                    ))
                break

            end = start + self.chunk_size
            chunk_text = text[start:end]
            
            # 智能断句：尽量在句末截断
            last_punct = max(chunk_text.rfind('。'), chunk_text.rfind('\n'), chunk_text.rfind('！'))
            if last_punct != -1 and last_punct > self.chunk_size // 2:
                end = start + last_punct + 1
                chunk_text = text[start:end]

            chunk_id = f"{source_name}_chunk_{chunk_idx}"
            chunks.append(DocumentChunk(
                chunk_id=chunk_id,
                source_file=source_name,
                content=chunk_text.strip()
            ))

            chunk_idx += 1
            # 步长推进：确保前进距离至少为 1 且不小于 (chunk_len - overlap)
            advance = len(chunk_text) - self.chunk_overlap
            start += max(1, advance)

        return chunks

    def build_index(self):
        """扫描本地知识库目录，构建内存向量库索引"""
        if not self.kb_dir.exists():
            self.kb_dir.mkdir(parents=True, exist_ok=True)
            print(f"[RAG Warning] Directory {self.kb_dir} created. Place your .md files here.")
            return

        md_files = list(self.kb_dir.glob("*.md")) + list(self.kb_dir.glob("*.markdown"))
        if not md_files:
            print(f"[RAG Warning] No markdown files found under {self.kb_dir}")
            return

        all_chunks = []
        for file_path in md_files:
            chunks = self._parse_and_chunk_markdown(file_path)
            all_chunks.extend(chunks)

        if not all_chunks:
            return

        contents = [c.content for c in all_chunks]
        embeddings = self.encoder.encode(contents, convert_to_numpy=True, normalize_embeddings=True)

        for chunk, emb in zip(all_chunks, embeddings):
            chunk.embedding = emb
            self.vector_store.append(chunk)

        print(f"[RAG Index] Successfully indexed {len(all_chunks)} chunks from {len(md_files)} files.")

    def search(self, query: str) -> Dict[str, Any]:
        """核心向量检索方法"""
        if not self.vector_store:
            return {
                "used": False,
                "context": "未检索到相关知识库文档。",
                "sources": [],
                "retrieved_chunks": [],
                "status": "empty_vector_store"
            }

        query_emb = self.encoder.encode(query, convert_to_numpy=True, normalize_embeddings=True)
        doc_embs = np.array([c.embedding for c in self.vector_store])
        scores = np.dot(doc_embs, query_emb)

        top_indices = np.argsort(scores)[::-1][:self.top_k]
        
        retrieved_chunks_info = []
        context_parts = []
        sources = set()

        for idx in top_indices:
            score = float(scores[idx])
            if score >= self.threshold:
                chunk = self.vector_store[idx]
                context_parts.append(f"【来源: {chunk.source_file}】\n{chunk.content}")
                sources.add(chunk.source_file)
                retrieved_chunks_info.append({
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source_file,
                    "score": round(score, 4),
                    "content": chunk.content
                })

        formatted_context = "\n\n---\n\n".join(context_parts) if context_parts else "未找到高相关度的本地知识。"
        has_matched = bool(context_parts)

        return {
            "used": has_matched,
            "context": formatted_context,
            "sources": list(sources),
            "retrieved_count": len(retrieved_chunks_info),
            "retrieved_chunks": retrieved_chunks_info,
            "status": "success" if has_matched else "no_relevant_context_found"
        }


# ==============================================================================
# 🔌 Agent 对接单例模式 (带有 Streamlit 缓存保护)
# ==============================================================================

_rag_instance: Optional[PetTravelRAGTool] = None

def get_rag_tool() -> PetTravelRAGTool:
    """获取 RAG 工具单例，多层保护避免重复加载模型占用内存"""
    global _rag_instance

    # 1. 优先尝试使用 Streamlit 资源缓存（如果是在 Streamlit 环境下运行）
    try:
        import streamlit as st

        @st.cache_resource(show_spinner="正在加载知识库向量模型...")
        def _get_cached_instance():
            return PetTravelRAGTool()

        return _get_cached_instance()
    except Exception:
        # 2. 如果不在 Streamlit 环境下（如纯 Python 终端运行测试），回退到全局变量单例
        if _rag_instance is None:
            _rag_instance = PetTravelRAGTool()
        return _rag_instance


def rag_search(query: str) -> Dict[str, Any]:
    """供 agent.py 调用的接口入口"""
    return get_rag_tool().search(query)


# ==============================================================================
# 🧪 测试与调试工具函数 (可灵活选择测试文件)
# ==============================================================================

def test_chunking(
    target: Union[str, int] = 0
):
    """
    灵活测试切片效果函数：
    
    Args:
        target: 可以是：
                - int (例如 0): 测试 src/knowledge_base/ 里的第 N 个文件
                - str (例如 "常见旅行风险.md"): 测试指定的单个文件名
                - str ("all"): 一次性测试并展示知识库里的所有文件
    """
    tool = get_rag_tool()
    md_files = list(tool.kb_dir.glob("*.md")) + list(tool.kb_dir.glob("*.markdown"))

    if not md_files:
        print("❌ 知识库目录为空，请先在 src/knowledge_base 放入 .md 文件。")
        return

    files_to_test = []

    # 判断传入的测试参数类型
    if isinstance(target, int):
        if 0 <= target < len(md_files):
            files_to_test.append(md_files[target])
        else:
            print(f"❌ 索引越界，当前共有 {len(md_files)} 个文件，有效范围: 0 ~ {len(md_files)-1}")
            return
    elif isinstance(target, str):
        if target.lower() == "all":
            files_to_test = md_files
        else:
            found = [f for f in md_files if f.name == target]
            if found:
                files_to_test.append(found[0])
            else:
                print(f"❌ 未能找到文件 '{target}'，当前可用文件: {[f.name for f in md_files]}")
                return

    # 开始循环测试展示
    for file_path in files_to_test:
        print(f"\n==================== 🛠️ Chunking 测试 [{file_path.name}] ====================")
        chunks = tool._parse_and_chunk_markdown(file_path)
        print(f"📦 共切分为 {len(chunks)} 个 Chunk (CHUNK_SIZE={tool.chunk_size}, OVERLAP={tool.chunk_overlap}):\n")

        for i, c in enumerate(chunks):
            print(f"--- Chunk #{i+1} [{c.chunk_id}] (长度: {len(c.content)} 字符) ---")
            print(f"{c.content}")
            print()


def test_retrieval(query: str):
    """测试检索效果函数"""
    tool = get_rag_tool()
    print(f"\n==================== 🔎 Retrieval 测试 [Query: '{query}'] ====================")
    
    result = tool.search(query)
    print(f"🎯 是否命中有效结果 (used): {result['used']}")
    print(f"📚 命中的数据源 (sources): {result['sources']}")
    print(f"📊 召回 Chunk 数量: {result['retrieved_count']} / Top-K={tool.top_k} (Threshold={tool.threshold})\n")

    if result["retrieved_chunks"]:
        for i, hit in enumerate(result["retrieved_chunks"]):
            print(f"-------- 匹配结果 #{i+1} --------")
            print(f"🆔 Chunk ID  : {hit['chunk_id']}")
            print(f"📄 Source    : {hit['source']}")
            print(f"⭐ Similarity: {hit['score']}")
            print(f"📝 Content   :\n{hit['content']}\n")
    else:
        print("⚠️ 未找到高于阈值的匹配文本。")


# ==============================================================================
# 🚀 测试入口使用示例
# ==============================================================================

if __name__ == "__main__":
    # 💡 测试方式 1：默认测试第 1 个文件 (索引为 0)
    test_chunking(0)

    # 💡 测试方式 2：按文件名测试指定文件
    # test_chunking("常见旅行风险.md")

    # 💡 测试方式 3：测试知识库下的所有文件
    # test_chunking("all")

    # 💡 测试检索效果
    #test_retrieval("带猫咪坐飞机需要准备什么手续和检疫证明？")