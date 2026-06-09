"""
RAG Pipeline — 编排 PDF 解析 → 文本分块 → 向量库构建 → 问答的全流程
"""
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional

from .pdf_reader import extract_pdf_text
from .text_splitter import split_into_chunks
from .vector_store import VectorStore

_log = logging.getLogger(__name__)


class Pipeline:
    """
    RAG Pipeline 主类。
    负责：
    1. PDF → 文本提取
    2. 文本分块
    3. 向量库构建 & 保存
    4. 问答接口
    """

    def __init__(
        self,
        data_dir: Path,
        pdf_filename: str = "2_2023商学院学生手册正文.pdf",
        pdf_subdir: str = "PDF_input",
        output_subdir: str = "output",
        output_basename: str = "handbook",
        max_chunk_size: int = 500,
        chunk_overlap: int = 50,
        page_offset: Optional[int] = None,
    ):
        """
        参数:
            data_dir: 数据根目录 (data/stock_data/)
            pdf_filename: PDF 文件名
            pdf_subdir: PDF 所在子目录
            output_subdir: 输出子目录
            output_basename: 输出文件基础名（不含扩展名）
            max_chunk_size: 分块最大字符数
            chunk_overlap: 分块重叠字符数
            page_offset: 目录页数（手动指定）。None = 自动检测。
                         例：page_offset=4 表示前4页为目录，正文页码从1开始
        """
        self.data_dir = Path(data_dir)
        self.pdf_path = self.data_dir / pdf_subdir / pdf_filename
        self.output_dir = self.data_dir / output_subdir
        self.faiss_path = self.output_dir / f"{output_basename}.faiss"
        self.chunks_json_path = self.output_dir / f"{output_basename}_chunks.json"

        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        self.page_offset = page_offset

        self.pages: Optional[List[Dict]] = None
        self.chunks: Optional[List[Dict]] = None
        self.store = VectorStore()

    # ==================== Step 1: PDF 解析 ====================

    def step_extract_text(self, force: bool = False) -> List[Dict]:
        """
        从 PDF 提取文本。
        如果 output 目录已有 chunks JSON，则跳过。
        """
        if not force and self.chunks_json_path.exists():
            _log.info(f"文本块已存在，跳过 PDF 解析: {self.chunks_json_path}")
            with open(self.chunks_json_path, 'r', encoding='utf-8') as f:
                self.chunks = json.load(f)
            return self.chunks

        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF 文件不存在: {self.pdf_path}")

        self.pages = extract_pdf_text(self.pdf_path, page_offset=self.page_offset)
        _log.info(f"Step 1 完成: PDF 解析 → {len(self.pages)} 页文本"
                  f"（目录页数: {'自动检测' if self.page_offset is None else self.page_offset}）")
        return self.pages

    # ==================== Step 2: 文本分块 ====================

    def step_chunk_text(self, force: bool = False) -> List[Dict]:
        """将页面文本切分为检索块"""
        if not force and self.chunks is not None:
            return self.chunks

        if self.pages is None:
            self.step_extract_text(force=force)

        if self.chunks is None:
            self.chunks = split_into_chunks(
                self.pages,
                max_chunk_size=self.max_chunk_size,
                overlap_size=self.chunk_overlap
            )
            # 保存分块结果
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with open(self.chunks_json_path, 'w', encoding='utf-8') as f:
                json.dump(self.chunks, f, ensure_ascii=False, indent=2)

        _log.info(f"Step 2 完成: 文本分块 → {len(self.chunks)} 个块")
        return self.chunks

    # ==================== Step 3: 向量库构建 ====================

    def step_build_vector_store(self, force: bool = False) -> VectorStore:
        """构建或加载 FAISS 向量库"""
        if not force and self.faiss_path.exists():
            _log.info(f"向量库已存在，直接加载: {self.faiss_path}")
            self.store.load(self.faiss_path)
            return self.store

        if self.chunks is None:
            self.step_chunk_text(force=force)

        self.store.build_from_chunks(self.chunks)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.store.save(self.faiss_path)

        _log.info(f"Step 3 完成: 向量库构建 → {self.store.index.ntotal} 个向量")
        return self.store

    # ==================== Step 4: 运行全流程 ====================

    def run(self, force: bool = False) -> VectorStore:
        """
        运行完整的数据处理流程:
        PDF解析 → 文本分块 → 向量库构建

        返回就绪的 VectorStore
        """
        _log.info("=" * 50)
        _log.info("Pipeline 开始运行")
        _log.info(f"  PDF: {self.pdf_path}")
        _log.info(f"  输出: {self.output_dir}")

        self.step_extract_text(force=force)
        self.step_chunk_text(force=force)
        self.step_build_vector_store(force=force)

        _log.info("Pipeline 运行完成！")
        _log.info("=" * 50)
        return self.store


def create_pipeline(data_dir: str = "data/stock_data", page_offset: Optional[int] = None) -> Pipeline:
    """
    工厂函数：创建 Pipeline 实例并加载已有向量库。

    参数:
        data_dir: 数据根目录
        page_offset: 目录页数。None = 自动检测。
    """
    pipeline = Pipeline(Path(data_dir), page_offset=page_offset)

    # 尝试加载已有向量库（加速启动）
    if pipeline.faiss_path.exists():
        pipeline.store.load(pipeline.faiss_path)
        # 也要加载 chunks 以便引用
        if pipeline.chunks_json_path.exists():
            with open(pipeline.chunks_json_path, 'r', encoding='utf-8') as f:
                pipeline.chunks = json.load(f)

    return pipeline


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

    data_dir = Path.cwd() / "data" / "stock_data"

    pipeline = Pipeline(data_dir)
    pipeline.run()

    # 测试问答
    from .qa_engine import ask
    result = ask("学生手册中关于考试纪律有哪些规定？", pipeline.store)
    print(f"\n{'=' * 50}")
    print(f"测试问答:\n{result['answer']}")
