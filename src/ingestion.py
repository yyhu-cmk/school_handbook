"""
索引构建与编排层 — 调用 embedding / vector_store 构建 BM25 和 FAISS 索引

数据流:
  chunked_reports/*.json  →  BM25Ingestor  →  bm25_indices/*.pkl
                          →  VectorDBIngestor  →  faiss_indices/*.faiss
                            (内部委托给 embedding.py + vector_store.py)
"""
import json
import pickle
from typing import List
from pathlib import Path
from tqdm import tqdm

from rank_bm25 import BM25Okapi

from .embedding import get_embeddings
from .vector_store import VectorStore


# ═══════════════════════════════════════════════════════════════════
# BM25Ingestor：BM25 稀疏检索索引构建
# ═══════════════════════════════════════════════════════════════════

class BM25Ingestor:
    """从分块报告中构建 BM25 索引并持久化。"""

    def create_bm25_index(self, chunks: List[str]) -> BM25Okapi:
        """从文本块列表创建 BM25 索引"""
        tokenized_chunks = [chunk.split() for chunk in chunks]
        return BM25Okapi(tokenized_chunks)

    def process_reports(self, all_reports_dir: Path, output_dir: Path):
        """批量处理所有分块报告，生成并保存 BM25 索引。

        参数:
            all_reports_dir: 存放 chunked JSON 报告的目录
            output_dir: 保存 BM25 索引 (.pkl) 的目录
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        all_report_paths = list(all_reports_dir.glob("*.json"))

        for report_path in tqdm(all_report_paths, desc="Building BM25 indices"):
            with open(report_path, 'r', encoding='utf-8') as f:
                report_data = json.load(f)

            # 从 content.chunks 提取文本
            text_chunks = [chunk['text'] for chunk in report_data['content']['chunks']]
            bm25_index = self.create_bm25_index(text_chunks)

            # 以 sha1 命名保存
            sha1 = report_data["metainfo"]["sha1"]
            output_file = output_dir / f"{sha1}.pkl"
            with open(output_file, 'wb') as f:
                pickle.dump(bm25_index, f)

        print(f"BM25: processed {len(all_report_paths)} reports → {output_dir}")


# ═══════════════════════════════════════════════════════════════════
# VectorDBIngestor：FAISS 稠密向量索引构建
# ═══════════════════════════════════════════════════════════════════

class VectorDBIngestor:
    """从分块报告中构建 FAISS 向量库并持久化。

    内部委托给:
      - embedding.get_embeddings()  → DashScope text-embedding-v1
      - vector_store.VectorStore     → FAISS IndexFlatIP 构建/保存
    """

    def process_reports(self, all_reports_dir: Path, output_dir: Path):
        """批量处理所有分块报告，生成并保存 FAISS 向量库。

        参数:
            all_reports_dir: 存放 chunked JSON 报告的目录
            output_dir: 保存 FAISS 索引 (.faiss) 的目录
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        all_report_paths = list(all_reports_dir.glob("*.json"))

        for report_path in tqdm(all_report_paths, desc="Building FAISS indices"):
            with open(report_path, 'r', encoding='utf-8') as f:
                report_data = json.load(f)

            # 提取文本块
            chunks = report_data['content']['chunks']

            # ---- 委托给 VectorStore ----
            store = VectorStore()
            store.build_from_chunks(chunks)

            # ---- 以 sha1 命名保存 ----
            sha1 = report_data["metainfo"]["sha1"]
            faiss_path = output_dir / f"{sha1}.faiss"
            store.save(faiss_path)

        print(f"FAISS: processed {len(all_report_paths)} reports → {output_dir}")
