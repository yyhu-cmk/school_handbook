"""
向量存储与检索 — 基于 FAISS 构建向量库并提供相似度搜索
"""
import os
import json
import logging
from pathlib import Path
from typing import List, Dict
import numpy as np
import faiss

from .embedding import get_embeddings

_log = logging.getLogger(__name__)


class VectorStore:
    """
    FAISS 向量库，封装构建、保存、加载和检索功能。
    使用内积 (IP) 作为相似度度量（等价于归一化后的余弦相似度）。
    """

    def __init__(self):
        self.index = None          # FAISS 索引
        self.chunks = []           # 文本块列表
        self.dimension = None      # 向量维度

    def build_from_chunks(self, chunks: List[Dict]) -> None:
        """
        从文本块列表构建 FAISS 向量库。

        参数:
            chunks: text_splitter 返回的文本块列表
        """
        _log.info(f"开始构建向量库，共 {len(chunks)} 个文本块...")

        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        # 获取所有文本的嵌入向量
        embeddings = get_embeddings(texts)
        self.dimension = len(embeddings[0])

        # 构建 FAISS 索引（内积 = 余弦相似度）
        embeddings_array = np.array(embeddings, dtype=np.float32)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings_array)

        _log.info(f"向量库构建完成: {self.index.ntotal} 个向量, 维度 {self.dimension}")

    def save(self, save_path: Path) -> None:
        """保存 FAISS 索引和文本块到磁盘"""
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # 保存 FAISS 索引（用 Python open 避免 C fopen 的中文路径编码问题）
        faiss_path = str(save_path)
        data = faiss.serialize_index(self.index)
        with open(faiss_path, 'wb') as f:
            f.write(data.tobytes())
        _log.info(f"FAISS 索引已保存到: {faiss_path}")

        # 保存文本块为 JSON
        chunks_path = save_path.with_suffix(".json")
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)
        _log.info(f"文本块已保存到: {chunks_path}")

    def load(self, load_path: Path) -> None:
        """从磁盘加载 FAISS 索引和文本块"""
        faiss_path = str(load_path)
        if not os.path.exists(faiss_path):
            raise FileNotFoundError(f"FAISS 文件不存在: {faiss_path}")

        # 用 Python open 读取并转为 numpy 数组，避免 C fopen 的中文路径编码问题
        with open(faiss_path, 'rb') as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        self.index = faiss.deserialize_index(data)
        self.dimension = self.index.d
        _log.info(f"FAISS 索引已加载: {self.index.ntotal} 个向量, 维度 {self.dimension}")

        chunks_path = load_path.with_suffix(".json")
        if os.path.exists(chunks_path):
            with open(chunks_path, 'r', encoding='utf-8') as f:
                self.chunks = json.load(f)
            _log.info(f"文本块已加载: {len(self.chunks)} 个块")
        else:
            _log.warning(f"文本块 JSON 文件不存在: {chunks_path}")

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        搜索与查询最相关的 top_k 个文本块。

        参数:
            query: 查询文本
            top_k: 返回结果数

        返回:
            [{"text": "...", "page": 1, "score": 0.85}, ...]
        """
        if self.index is None:
            raise RuntimeError("向量库未初始化，请先 build 或 load")

        from .embedding import get_single_embedding

        # 获取查询向量
        query_emb = get_single_embedding(query)
        query_array = np.array(query_emb, dtype=np.float32).reshape(1, -1)

        # 搜索
        actual_k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_array, actual_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.chunks):
                chunk = self.chunks[idx]
                results.append({
                    "text": chunk["text"],
                    "page": chunk["page"],
                    "score": round(float(dist), 4),
                    "chunk_id": chunk["chunk_id"],
                    "char_count": chunk["char_count"]
                })

        return results

    @property
    def is_ready(self) -> bool:
        """向量库是否已就绪"""
        return self.index is not None and len(self.chunks) > 0


# 全局单例
_store = VectorStore()


def get_store() -> VectorStore:
    """获取全局 VectorStore 实例"""
    return _store


if __name__ == "__main__":
    from pathlib import Path
    from dotenv import load_dotenv
    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    # 测试加载
    store = VectorStore()
    faiss_path = Path("data/stock_data/output/handbook.faiss")
    if faiss_path.exists():
        store.load(faiss_path)
        results = store.search("考试纪律有哪些规定？", top_k=3)
        for r in results:
            print(f"\n页码 {r['page']} | 分数 {r['score']}")
            print(r['text'][:200])
    else:
        print("向量库尚未构建，请先运行 pipeline.py")
