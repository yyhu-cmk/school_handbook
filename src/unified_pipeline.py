"""
统一 RAG 管线 — 串联 PDF 读取 → 结构化解析 → 文本清洗 → 分块 → 嵌入 → 索引构建

数据流:
                         ┌─ OCR 引擎 ──────────────────────────┐
                         │  pdf_reader (PaddleOCR)              │
                         │  中文 OCR 文本提取                    │
                         └──────────────┬───────────────────────┘
                                        │ [{"page":N, "text":"..."}]
                                        ▼
                         ┌─ 结构引擎 ───────────────────────────┐
                         │  pdf_parsing (Docling)               │
                         │  布局/表格/图片 + OCR 文本合并         │
                         └──────────────┬───────────────────────┘
                                        │ {metainfo, content, tables, pictures}
                                        ▼
                         ┌─ 清洗分块 ───────────────────────────┐
                         │  parsed_reports_merging              │
                         │  文本清洗 → text_splitter 分块        │
                         └──────────────┬───────────────────────┘
                                        │ {metainfo, content: {chunks, pages}}
                                        ▼
                         ┌─ 索引编排 ───────────────────────────┐
                         │  ingestion                          │
                         │  ├─ BM25Ingestor → .pkl             │
                         │  └─ VectorDBIngestor                │
                         │       ├─ embedding (DashScope)      │
                         │       └─ vector_store (FAISS) → .faiss
                         └─────────────────────────────────────┘

用法:
    from src.unified_pipeline import UnifiedPipeline

    pipeline = UnifiedPipeline(
        pdf_dir=Path("data/stock_data/PDF_input"),
        work_dir=Path("data/stock_data/output"),
    )
    pipeline.run()
"""

import logging
from pathlib import Path
from typing import List, Optional

from .pdf_parsing import PDFParser
from .parsed_reports_merging import PageTextPreparation
from .ingestion import BM25Ingestor, VectorDBIngestor

_log = logging.getLogger(__name__)


class UnifiedPipeline:
    """统一 RAG 管线：从原始 PDF 到可检索的 BM25 + FAISS 索引。"""

    def __init__(
        self,
        pdf_dir: Path,
        work_dir: Path,
        # ---- OCR 参数 ----
        ocr_dpi: int = 250,
        ocr_preprocess: bool = True,
        page_offset: Optional[int] = None,
        # ---- 分块参数 ----
        max_chunk_size: int = 500,
        chunk_overlap: int = 50,
        # ---- 并行参数 ----
        num_threads: int = None,
        optimal_workers: int = None,
        # ---- 元数据 ----
        csv_metadata_path: Path = None,
    ):
        """
        参数:
            pdf_dir: 原始 PDF 文件目录
            work_dir: 工作目录（中间产物和索引均输出到此目录的子目录中）
            ocr_dpi: pdf_reader OCR 渲染分辨率
            ocr_preprocess: 是否对 OCR 图像做预处理（对比度增强 + 锐化）
            page_offset: 目录页数（手动指定，None = 自动检测）
            max_chunk_size: 文本分块最大字符数
            chunk_overlap: 相邻块重叠字符数
            num_threads: Docling 线程数
            optimal_workers: 并行 worker 数
            csv_metadata_path: CSV 元数据文件路径（学生手册场景）
        """
        self.pdf_dir = Path(pdf_dir)
        self.work_dir = Path(work_dir)

        # 子目录
        self.parsed_dir = self.work_dir / "parsed_pdfs"        # pdf_parsing 输出
        self.chunked_dir = self.work_dir / "chunked_reports"   # merging 输出
        self.bm25_dir = self.work_dir / "bm25_indices"         # BM25 索引
        self.faiss_dir = self.work_dir / "faiss_indices"       # FAISS 索引

        # 参数
        self.ocr_dpi = ocr_dpi
        self.ocr_preprocess = ocr_preprocess
        self.page_offset = page_offset
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        self.num_threads = num_threads
        self.optimal_workers = optimal_workers
        self.csv_metadata_path = csv_metadata_path

    # ==================== 全流程 ====================

    def run(self) -> dict:
        """运行完整管线，返回各阶段产物路径的字典。"""
        _log.info("=" * 60)
        _log.info("UnifiedPipeline 开始运行")
        _log.info(f"  PDF 目录:   {self.pdf_dir}")
        _log.info(f"  工作目录:   {self.work_dir}")
        _log.info(f"  OCR DPI:    {self.ocr_dpi}")
        _log.info(f"  分块大小:   {self.max_chunk_size}")
        _log.info("=" * 60)

        # Step 1: PDF 解析（OCR + Docling）
        step1_output = self.step_parse_pdfs()

        # Step 2: 文本清洗 + 分块
        step2_output = self.step_process_reports()

        # Step 3: 构建 BM25 索引
        step3_output = self.step_build_bm25()

        # Step 4: 构建 FAISS 向量库
        step4_output = self.step_build_faiss()

        _log.info("=" * 60)
        _log.info("UnifiedPipeline 运行完成！")
        _log.info(f"  解析报告: {step1_output}")
        _log.info(f"  分块报告: {step2_output}")
        _log.info(f"  BM25 索引: {step3_output}")
        _log.info(f"  FAISS 索引: {step4_output}")
        _log.info("=" * 60)

        return {
            "parsed_dir": step1_output,
            "chunked_dir": step2_output,
            "bm25_dir": step3_output,
            "faiss_dir": step4_output,
        }

    # ==================== Step 1: PDF 解析 ====================

    def step_parse_pdfs(self, force: bool = False) -> Path:
        """pdf_reader (OCR) + pdf_parsing (Docling) 双引擎解析。

        输出: work_dir/parsed_pdfs/*.json
        """
        if not force and self.parsed_dir.exists() and list(self.parsed_dir.glob("*.json")):
            _log.info(f"Step 1 跳过: 已存在解析报告 → {self.parsed_dir}")
            return self.parsed_dir

        pdf_paths = list(self.pdf_dir.glob("*.pdf"))
        if not pdf_paths:
            raise FileNotFoundError(f"目录中无 PDF 文件: {self.pdf_dir}")

        _log.info(f"Step 1: 双引擎解析 {len(pdf_paths)} 个 PDF...")

        parser = PDFParser(
            output_dir=self.parsed_dir,
            num_threads=self.num_threads,
            csv_metadata_path=self.csv_metadata_path,
        )

        parser.parse_and_export_with_ocr(
            input_doc_paths=pdf_paths,
            ocr_dpi=self.ocr_dpi,
            ocr_preprocess=self.ocr_preprocess,
            page_offset=self.page_offset,
        )

        _log.info(f"Step 1 完成: {len(list(self.parsed_dir.glob('*.json')))} 个解析报告")
        return self.parsed_dir

    # ==================== Step 2: 文本清洗 + 分块 ====================

    def step_process_reports(self, force: bool = False) -> Path:
        """清洗 Docling 输出，调用 text_splitter 分块。

        输入: work_dir/parsed_pdfs/*.json
        输出: work_dir/chunked_reports/*.json
        """
        if not force and self.chunked_dir.exists() and list(self.chunked_dir.glob("*.json")):
            _log.info(f"Step 2 跳过: 已存在分块报告 → {self.chunked_dir}")
            return self.chunked_dir

        _log.info("Step 2: 文本清洗 + 分块...")

        processor = PageTextPreparation()
        processor.process_reports(
            reports_dir=self.parsed_dir,
            output_dir=self.chunked_dir,
            max_chunk_size=self.max_chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        _log.info(f"Step 2 完成: {len(list(self.chunked_dir.glob('*.json')))} 个分块报告")
        return self.chunked_dir

    # ==================== Step 3: BM25 索引 ====================

    def step_build_bm25(self, force: bool = False) -> Path:
        """构建 BM25 稀疏检索索引。

        输入: work_dir/chunked_reports/*.json
        输出: work_dir/bm25_indices/*.pkl
        """
        if not force and self.bm25_dir.exists() and list(self.bm25_dir.glob("*.pkl")):
            _log.info(f"Step 3 跳过: 已存在 BM25 索引 → {self.bm25_dir}")
            return self.bm25_dir

        _log.info("Step 3: 构建 BM25 索引...")

        ingestor = BM25Ingestor()
        ingestor.process_reports(
            all_reports_dir=self.chunked_dir,
            output_dir=self.bm25_dir,
        )

        _log.info(f"Step 3 完成: {len(list(self.bm25_dir.glob('*.pkl')))} 个 BM25 索引")
        return self.bm25_dir

    # ==================== Step 4: FAISS 向量库 ====================

    def step_build_faiss(self, force: bool = False) -> Path:
        """构建 FAISS 稠密向量索引。

        输入: work_dir/chunked_reports/*.json
        输出: work_dir/faiss_indices/*.faiss
        """
        if not force and self.faiss_dir.exists() and list(self.faiss_dir.glob("*.faiss")):
            _log.info(f"Step 4 跳过: 已存在 FAISS 索引 → {self.faiss_dir}")
            return self.faiss_dir

        _log.info("Step 4: 构建 FAISS 向量库...")

        ingestor = VectorDBIngestor()
        ingestor.process_reports(
            all_reports_dir=self.chunked_dir,
            output_dir=self.faiss_dir,
        )

        _log.info(f"Step 4 完成: {len(list(self.faiss_dir.glob('*.faiss')))} 个 FAISS 索引")
        return self.faiss_dir


# ==================== 便捷入口 ====================

def run_unified_pipeline(
    pdf_dir: str = "data/stock_data/PDF_input",
    work_dir: str = "data/stock_data/output",
    **kwargs,
) -> dict:
    """一键运行统一管线。

    示例:
        run_unified_pipeline(
            pdf_dir="data/stock_data/PDF_input",
            work_dir="data/stock_data/output",
            page_offset=4,
        )
    """
    pipeline = UnifiedPipeline(
        pdf_dir=Path(pdf_dir),
        work_dir=Path(work_dir),
        **kwargs,
    )
    return pipeline.run()


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s'
    )

    # 使用项目标准目录结构
    data_dir = Path.cwd() / "data" / "stock_data"
    pdf_dir = data_dir / "PDF_input"
    work_dir = data_dir / "output"

    if not pdf_dir.exists():
        print(f"PDF 目录不存在: {pdf_dir}")
        print("请将 PDF 文件放入 data/stock_data/PDF_input/ 后运行")
        exit(1)

    result = run_unified_pipeline(
        pdf_dir=str(pdf_dir),
        work_dir=str(work_dir),
    )
    print(f"\n完成! 产物目录:\n{result}")
