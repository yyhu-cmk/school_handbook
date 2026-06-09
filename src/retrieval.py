import json
import logging
from typing import List, Tuple, Dict, Union
from rank_bm25 import BM25Okapi
import pickle
from pathlib import Path
import faiss
from openai import OpenAI
from dotenv import load_dotenv
import os
import numpy as np
from src.reranking import LLMReranker
import hashlib
import pandas as pd
import time

_log = logging.getLogger(__name__)

class BM25Retriever:
    def __init__(self, bm25_db_dir: Path, documents_dir: Path):
        # 初始化BM25检索器，指定BM25索引和文档目录
        self.bm25_db_dir = bm25_db_dir
        self.documents_dir = documents_dir

    def retrieve(self, query: str, top_n: int = 10, return_parent_pages: bool = False) -> List[Dict]:
        """检索相关文本块 —— 学生手册等项目的统一检索入口。

        在 BM25 索引中搜索与 query 最相关的 top_n 个 chunk，
        返回包含 chunk_id、page、text、distance 的结果列表。

        参数:
            query: 检索查询语句
            top_n: 返回结果数
            return_parent_pages: 是否返回完整页面（而非分块）

        返回:
            [{"distance": score, "page": int, "text": str, "chunk_id": int, ...}, ...]
        """
        return self.retrieve_all(query, top_n, return_parent_pages)

    def retrieve_all(self, query: str, top_n: int = 10, return_parent_pages: bool = False) -> List[Dict]:
        """跨项目检索：在所有BM25索引中搜索，返回全局top_n结果。

        遍历 bm25_db_dir 下所有 .pkl 索引，对 query 计算 BM25 分数，
        汇总后按分数降序排列，返回前 top_n 条。

        参数:
            query: 检索查询语句
            top_n: 返回结果数
            return_parent_pages: 是否返回完整页面（而非分块）

        返回:
            [{"distance": score, "page": int, "text": str, "chunk_id": int}, ...]
        """
        all_scored = []  # 暂存所有文档的 (score, chunk, parent_page, sha1) 用于排序

        # 遍历所有文档
        for doc_path in self.documents_dir.glob("*.json"):
            with open(doc_path, 'r', encoding='utf-8') as f:
                document = json.load(f)

            sha1 = document["metainfo"].get("sha1")
            if not sha1:
                continue

            bm25_path = self.bm25_db_dir / f"{sha1}.pkl"
            if not bm25_path.exists():
                continue

            with open(bm25_path, 'rb') as f:
                bm25_index = pickle.load(f)

            chunks = document["content"]["chunks"]
            pages = document["content"]["pages"]
            company_name = document["metainfo"].get("company_name", sha1)

            # 计算BM25分数
            tokenized_query = query.split()
            scores = bm25_index.get_scores(tokenized_query)

            for idx, score in enumerate(scores):
                chunk = chunks[idx]
                parent_page = next(
                    (page for page in pages if page["page"] == chunk["page"]),
                    None
                )
                all_scored.append({
                    "score": float(score),
                    "chunk": chunk,
                    "parent_page": parent_page,
                    "company_name": company_name,
                    "sha1": sha1,
                })

        # 按分数降序排列
        all_scored.sort(key=lambda x: x["score"], reverse=True)

        # 取top_n，去重页面（可选）
        actual_top_n = min(top_n, len(all_scored))
        retrieval_results = []
        seen_pages = set()

        for item in all_scored:
            if len(retrieval_results) >= actual_top_n:
                break

            if return_parent_pages:
                if item["parent_page"] is None:
                    continue
                page_key = (item["sha1"], item["parent_page"]["page"])
                if page_key not in seen_pages:
                    seen_pages.add(page_key)
                    retrieval_results.append({
                        "distance": item["score"],
                        "page": item["parent_page"]["page"],
                        "text": item["parent_page"]["text"],
                        "chunk_id": item["chunk"].get("chunk_id"),
                    })
            else:
                retrieval_results.append({
                    "distance": item["score"],
                    "page": item["chunk"]["page"],
                    "text": item["chunk"]["text"],
                    "chunk_id": item["chunk"].get("chunk_id"),
                })

        return retrieval_results



class VectorRetriever:
    def __init__(
        self,
        vector_db_dir: Path = None,
        documents_dir: Path = None,
        embedding_provider: str = "dashscope",
        # ---- 单文档模式（学生手册等）----
        faiss_path: Path = None,
        chunks_path: Path = None,
    ):
        """初始化向量检索器，支持两种模式。

        多文档模式（公司年报）:
            vector_db_dir: FAISS 索引目录
            documents_dir: 分块报告 JSON 目录（{metainfo, content: {chunks, pages}} 格式）

        单文档模式（学生手册）:
            faiss_path:  单个 FAISS 索引文件路径
            chunks_path: 单个 chunks JSON 文件路径（[{chunk_id, text, page, char_count}] 格式）
        """
        self.vector_db_dir = vector_db_dir
        self.documents_dir = documents_dir
        self.embedding_provider = embedding_provider.lower()
        self.llm = self._set_up_llm()

        # 单文档模式标记
        self._single_doc_mode = (faiss_path is not None)

        if self._single_doc_mode:
            self._load_single_document(faiss_path, chunks_path)
        else:
            self.all_dbs = self._load_dbs()

    def _set_up_llm(self):
        # 根据 embedding_provider 初始化对应的 LLM 客户端
        load_dotenv()
        if self.embedding_provider == "openai":
            llm = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                timeout=None,
                max_retries=2
            )
            return llm
        elif self.embedding_provider == "dashscope":
            import dashscope
            dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")
            return None  # dashscope 不需要 client 对象
        else:
            raise ValueError(f"不支持的 embedding provider: {self.embedding_provider}")

    def _get_embedding(self, text: str):
        # 根据 embedding_provider 获取文本的向量表示
        if self.embedding_provider == "openai":
            embedding = self.llm.embeddings.create(
                input=text,
                model="text-embedding-3-large"
            )
            return embedding.data[0].embedding
        elif self.embedding_provider == "dashscope":
            import dashscope
            rsp = dashscope.TextEmbedding.call(
                model="text-embedding-v1",
                input=[text]
            )
            # 兼容 dashscope 返回格式，不能用 resp.output，需用 resp['output']
            if 'output' in rsp and 'embeddings' in rsp['output']:
                # 多条输入（本处只有一条）
                emb = rsp['output']['embeddings'][0]
                if emb['embedding'] is None or len(emb['embedding']) == 0:
                    raise RuntimeError(f"DashScope返回的embedding为空，text_index={emb.get('text_index', None)}")
                return emb['embedding']
            elif 'output' in rsp and 'embedding' in rsp['output']:
                # 兼容单条输入格式
                if rsp['output']['embedding'] is None or len(rsp['output']['embedding']) == 0:
                    raise RuntimeError("DashScope返回的embedding为空")
                return rsp['output']['embedding']
            else:
                raise RuntimeError(f"DashScope embedding API返回格式异常: {rsp}")
        else:
            raise ValueError(f"不支持的 embedding provider: {self.embedding_provider}")

    @staticmethod
    def set_up_llm():
        # 静态方法，初始化OpenAI LLM
        load_dotenv()
        llm = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            timeout=None,
            max_retries=2
        )
        return llm

    def _load_dbs(self):
        # 加载所有向量库和对应文档，建立映射
        all_dbs = []
        all_documents_paths = list(self.documents_dir.glob('*.json'))
        for document_path in all_documents_paths:
            try:
                with open(document_path, 'r', encoding='utf-8') as f:
                    document = json.load(f)
            except Exception as e:
                _log.error(f"Error loading JSON from {document_path.name}: {e}")
                continue
            # 用 metainfo['sha1'] 拼接 faiss 文件名
            sha1 = document.get('metainfo', {}).get('sha1', None)
            if not sha1:
                _log.warning(f"No sha1 found in metainfo for document {document_path.name}")
                continue
            faiss_path = self.vector_db_dir / f"{sha1}.faiss"
            if not faiss_path.exists():
                _log.warning(f"No matching vector DB found for document {document_path.name} (sha1={sha1})")
                continue
            try:
                vector_db = faiss.read_index(str(faiss_path))
            except Exception as e:
                _log.error(f"Error reading vector DB for {document_path.name}: {e}")
                continue
            report = {
                "name": sha1,
                "vector_db": vector_db,
                "document": document
            }
            all_dbs.append(report)
        return all_dbs

    def _load_single_document(self, faiss_path: Path, chunks_path: Path):
        """单文档模式：加载一个 FAISS 索引 + chunks JSON（学生手册等场景）。

        chunks JSON 格式为扁平数组: [{"chunk_id": 0, "text": "...", "page": 1, "char_count": 300}, ...]
        """
        if not faiss_path.exists():
            raise FileNotFoundError(f"FAISS 文件不存在: {faiss_path}")

        vector_db = faiss.read_index(str(faiss_path))

        if chunks_path is None:
            # 自动推断：faiss_path 同目录下同名 .json
            chunks_path = faiss_path.with_suffix(".json")

        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks JSON 文件不存在: {chunks_path}")

        with open(chunks_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)

        # 构建与多文档模式兼容的内部数据结构
        self.all_dbs = [{
            "name": faiss_path.stem,
            "vector_db": vector_db,
            "document": {
                "metainfo": {
                    "sha1": faiss_path.stem,
                },
                "content": {
                    "chunks": chunks,
                    "pages": [],
                }
            }
        }]

    @staticmethod
    def get_strings_cosine_similarity(str1, str2):
        # 计算两个字符串的余弦相似度（通过嵌入）
        llm = VectorRetriever.set_up_llm()
        embeddings = llm.embeddings.create(input=[str1, str2], model="text-embedding-3-large")
        embedding1 = embeddings.data[0].embedding
        embedding2 = embeddings.data[1].embedding
        similarity_score = np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))
        similarity_score = round(similarity_score, 4)
        return similarity_score

    def retrieve(
        self,
        query: str,
        top_n: int = 10,
        return_parent_pages: bool = False
    ) -> List[Dict]:
        """检索相关文本块 —— 学生手册等项目的统一检索入口。

        在向量库中搜索与 query 语义最相近的 top_n 个 chunk，
        返回包含 chunk_id、page、text、distance 的结果列表。

        单文档模式（学生手册）: 在唯一的 FAISS 索引中检索
        多文档模式（公司年报）: 跨所有 FAISS 索引全局检索

        参数:
            query: 检索查询语句
            top_n: 返回结果数
            return_parent_pages: 是否返回完整页面（而非分块）

        返回:
            [{"distance": float, "page": int, "text": str, "chunk_id": int, ...}, ...]
        """
        return self.retrieve_all_projects(query, top_n, return_parent_pages)

    def retrieve_all(self, company_name: str) -> List[Dict]:
        # 检索公司所有文本块，返回全部内容
        target_report = None
        for report in self.all_dbs:
            document = report.get("document", {})
            metainfo = document.get("metainfo")
            if not metainfo:
                continue
            if metainfo.get("company_name") == company_name:
                target_report = report
                break
        
        if target_report is None:
            _log.error(f"No report found with '{company_name}' company name.")
            raise ValueError(f"No report found with '{company_name}' company name.")
        
        document = target_report["document"]
        pages = document["content"]["pages"]
        
        all_pages = []
        for page in sorted(pages, key=lambda p: p["page"]):
            result = {
                "distance": 0.5,
                "page": page["page"],
                "text": page["text"]
            }
            all_pages.append(result)
            
        return all_pages

    def retrieve_all_projects(
        self,
        query: str,
        top_n: int = 10,
        return_parent_pages: bool = False
    ) -> List[Dict]:
        """跨项目向量检索：在所有FAISS向量库中搜索，返回全局top_n结果。

        遍历 self.all_dbs 中所有已加载的向量库，对 query 分别进行向量检索，
        汇总后按距离降序排列，返回前 top_n 条。

        参数:
            query: 检索查询语句
            top_n: 返回结果数
            return_parent_pages: 是否返回完整页面（而非分块）

        返回:
            [{"distance": float, "page": int, "text": str, "chunk_id": int}, ...]
        """
        embedding = self._get_embedding(query)
        embedding_array = np.array(embedding, dtype=np.float32).reshape(1, -1)

        all_scored = []  # 暂存所有文档的 (distance, chunk, parent_page, sha1) 用于排序

        for report in self.all_dbs:
            document = report.get("document", {})
            vector_db = report.get("vector_db")
            if vector_db is None:
                continue

            sha1 = report.get("name", "")
            company_name = document.get("metainfo", {}).get("company_name", sha1)
            chunks = document.get("content", {}).get("chunks", [])
            pages = document.get("content", {}).get("pages", [])

            if not chunks:
                continue

            # 每个库取 top_n 条候选（最后汇总再截断）
            k = min(top_n, vector_db.ntotal, len(chunks))
            if k == 0:
                continue

            distances, indices = vector_db.search(x=embedding_array, k=k)

            for distance, idx in zip(distances[0], indices[0]):
                if idx < 0 or idx >= len(chunks):
                    continue
                chunk = chunks[idx]
                parent_page = None
                if pages:
                    parent_page = next(
                        (page for page in pages if page["page"] == chunk.get("page")),
                        None
                    )
                all_scored.append({
                    "distance": float(distance),
                    "chunk": chunk,
                    "parent_page": parent_page,
                    "company_name": company_name,
                    "sha1": sha1,
                })

        # 按距离降序排列（FAISS IP 越大越相关）
        all_scored.sort(key=lambda x: x["distance"], reverse=True)

        # 取top_n
        actual_top_n = min(top_n, len(all_scored))
        retrieval_results = []
        seen_pages = set()

        for item in all_scored:
            if len(retrieval_results) >= actual_top_n:
                break

            if return_parent_pages:
                if item["parent_page"] is None:
                    continue
                page_key = (item["sha1"], item["parent_page"]["page"])
                if page_key not in seen_pages:
                    seen_pages.add(page_key)
                    retrieval_results.append({
                        "distance": item["distance"],
                        "page": item["parent_page"]["page"],
                        "text": item["parent_page"]["text"],
                        "chunk_id": item["chunk"].get("chunk_id"),
                    })
            else:
                retrieval_results.append({
                    "distance": item["distance"],
                    "page": item["chunk"].get("page", 0),
                    "text": item["chunk"]["text"],
                    "chunk_id": item["chunk"].get("chunk_id"),
                })

        return retrieval_results


class HybridRetriever:
    def __init__(
        self,
        vector_db_dir: Path = None,
        documents_dir: Path = None,
        # ---- 单文档模式（学生手册等）----
        faiss_path: Path = None,
        chunks_path: Path = None,
    ):
        """初始化混合检索器，支持两种模式。

        多文档模式（公司年报）:
            vector_db_dir: FAISS 索引目录
            documents_dir: 分块报告 JSON 目录

        单文档模式（学生手册）:
            faiss_path:  单个 FAISS 索引文件路径
            chunks_path: 单个 chunks JSON 文件路径
        """
        self.vector_retriever = VectorRetriever(
            vector_db_dir=vector_db_dir,
            documents_dir=documents_dir,
            faiss_path=faiss_path,
            chunks_path=chunks_path,
        )
        self.reranker = LLMReranker()

    def retrieve(
        self,
        query: str,
        top_n: int = 6,
        llm_reranking_sample_size: int = 28,
        documents_batch_size: int = 10,
        llm_weight: float = 0.7,
        return_parent_pages: bool = False
    ) -> List[Dict]:
        """检索相关文本块 —— 学生手册等项目的统一检索入口。

        向量检索 + LLM 重排，返回最相关的 top_n 个 chunk。
        单文档模式下只需传入 faiss_path + chunks_path 即可。

        参数：
            query: 检索查询语句
            top_n: 最终返回结果数
            llm_reranking_sample_size: 首轮向量检索的候选数量
            documents_batch_size: 每次送入LLM重排的文档数
            llm_weight: LLM分数权重（0-1）
            return_parent_pages: 是否返回完整页面（而非分块）

        返回：
            经过重排的文档字典列表，包含 chunk_id、page、text、combined_score 等字段
        """
        return self.retrieve_all_projects(
            query=query,
            llm_reranking_sample_size=llm_reranking_sample_size,
            documents_batch_size=documents_batch_size,
            top_n=top_n,
            llm_weight=llm_weight,
            return_parent_pages=return_parent_pages,
        )

    def retrieve_all_projects(
        self,
        query: str,
        llm_reranking_sample_size: int = 28,
        documents_batch_size: int = 10,
        top_n: int = 6,
        llm_weight: float = 0.7,
        return_parent_pages: bool = False
    ) -> List[Dict]:
        """跨项目混合检索：在所有向量库中检索 + LLM重排，返回全局top_n结果。

        先调用 VectorRetriever.retrieve_all_projects() 获取全局候选集，
        再用 LLMReranker 对候选结果进行重排。

        参数：
            query: 检索查询语句
            llm_reranking_sample_size: 首轮向量检索返回的全局候选数量
            documents_batch_size: 每次送入LLM重排的文档数
            top_n: 最终返回的重排结果数量
            llm_weight: LLM分数权重（0-1）
            return_parent_pages: 是否返回完整页面（而非分块）

        返回：
            经过重排的文档字典列表，包含 combined_score、chunk_id、page、text 等字段
        """
        t0 = time.time()
        # 首先用向量检索器获取跨项目初步结果
        print("[计时] [HybridRetriever] 开始跨项目向量检索 ...")
        vector_results = self.vector_retriever.retrieve_all_projects(
            query=query,
            top_n=llm_reranking_sample_size,
            return_parent_pages=return_parent_pages
        )
        t1 = time.time()
        print(f"[计时] [HybridRetriever] 跨项目向量检索耗时: {t1-t0:.2f} 秒")

        if not vector_results:
            print("[计时] [HybridRetriever] 未检索到任何结果")
            return []

        # 使用LLM对结果进行重排
        print("[计时] [HybridRetriever] 开始LLM重排 ...")
        reranked_results = self.reranker.rerank_documents(
            query=query,
            documents=vector_results,
            documents_batch_size=documents_batch_size,
            llm_weight=llm_weight
        )
        t2 = time.time()
        print(f"[计时] [HybridRetriever] LLM重排耗时: {t2-t1:.2f} 秒")
        print(f"[计时] [HybridRetriever] 总耗时: {t2-t0:.2f} 秒")
        return reranked_results[:top_n]
