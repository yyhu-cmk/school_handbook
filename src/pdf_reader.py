"""
PDF 文本提取器 — 使用 pymupdf 渲染 + PaddleOCR 2.x 识别中文

特性：
- 图像预处理（对比度增强、锐化）提升 OCR 准确率
- 自动检测目录页数，目录页使用 PDF 原始页码，正文页使用印刷页码
- 文本后处理清理 OCR 伪影
- 适用于方正书版等特殊字体编码的 PDF
"""
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import logging
import re
import numpy as np

_log = logging.getLogger(__name__)

# 全局 OCR 实例（延迟初始化）
_ocr = None

# 目录页特征：行尾带括号页码，如 "管理规定（3）" 或 "...(14)"
_TOC_ENTRY_PATTERN = re.compile(r'[（(]\s*\d{1,4}\s*[）)]\s*$')


def _get_ocr():
    """获取或初始化 PaddleOCR（单例）"""
    global _ocr
    if _ocr is None:
        from paddleocr import PaddleOCR
        _log.info("正在初始化 PaddleOCR 中文识别引擎（首次加载会下载模型）...")
        _ocr = PaddleOCR(use_angle_cls=True, lang='ch', show_log=False)
        _log.info("PaddleOCR 初始化完成")
    return _ocr


# ==================== 图像预处理 ====================

def _preprocess_image(img_array: np.ndarray) -> np.ndarray:
    """预处理图像：灰度转换 + 对比度增强 + 锐化"""
    try:
        from PIL import Image, ImageEnhance
    except ImportError:
        _log.warning("Pillow 未安装，跳过图像预处理")
        if img_array.ndim == 3 and img_array.shape[2] >= 3:
            return img_array[:, :, :3]
        return img_array

    if img_array.ndim == 3:
        if img_array.shape[2] == 4:
            img_array = img_array[:, :, :3]
        if img_array.shape[2] == 3:
            img = Image.fromarray(img_array).convert('L')
        else:
            img = Image.fromarray(img_array)
    else:
        img = Image.fromarray(img_array)

    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.8)
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(2.0)
    return np.array(img)


# ==================== OCR 单页提取 ====================

def _ocr_page(img_array: np.ndarray, ocr) -> List[Tuple[float, str]]:
    """对单页图像做 OCR，返回按 y 坐标排序的文本行列表 [(y_center, text), ...]"""
    result = ocr.ocr(img_array, cls=True)
    if not result or not result[0]:
        return []

    lines = []
    for box_and_text in result[0]:
        text = box_and_text[1][0]
        box = box_and_text[0]
        y_center = (box[0][1] + box[2][1]) / 2
        lines.append((y_center, text))

    lines.sort(key=lambda x: x[0])
    return lines


# ==================== 目录页检测 ====================

def _looks_like_toc(lines: List[Tuple[float, str]]) -> bool:
    """
    判断页面是否为目录页。特征：
    1. 页面顶部出现 "目" 或 "目录"
    2. 或大量行以括号页码结尾（TOC 条目特征）
    """
    if not lines:
        return False

    texts = [t.strip() for _, t in lines]

    # 顶部关键词
    for t in texts[:5]:
        if '目录' in t or re.match(r'^目\s*$', t) or t == '目':
            return True

    # TOC 条目占比
    toc_count = sum(1 for t in texts if _TOC_ENTRY_PATTERN.search(t))
    if len(texts) > 3 and toc_count / len(texts) > 0.3:
        return True

    return False


def _detect_toc_page_count(
    pdf_path: Path,
    dpi: int,
    preprocess: bool,
    max_scan: int = 15,
) -> int:
    """
    扫描 PDF 前 max_scan 页，检测连续的目录页数量。

    从第 0 页开始，连续标记为目录页的页数即为目录页数。
    一旦遇到非目录页，检测结束。
    """
    import fitz
    ocr = _get_ocr()
    doc = fitz.open(str(pdf_path))
    toc_count = 0

    for i in range(min(max_scan, len(doc))):
        page = doc[i]
        pix = page.get_pixmap(dpi=dpi)
        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )
        if img_array.shape[2] == 4:
            img_array = img_array[:, :, :3]
        if preprocess:
            img_array = _preprocess_image(img_array)
            if img_array.ndim == 2:
                img_array = np.stack([img_array] * 3, axis=-1)

        lines = _ocr_page(img_array, ocr)
        if _looks_like_toc(lines):
            toc_count += 1
        else:
            break

    total = len(doc)
    doc.close()
    _log.info(f"检测到目录页: {toc_count} 页（前 {min(max_scan, total)} 页中）")
    return toc_count


# ==================== 文本后处理 ====================

def _clean_text(text: str) -> str:
    """清理 OCR 伪影，规范化空白"""
    text = re.sub(r'\.{3,}', '', text)
    text = re.sub(r'…{2,}', '', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# ==================== 主提取函数 ====================

def extract_pdf_text(
    pdf_path: Path,
    dpi: int = 250,
    start_page: int = 0,
    end_page: Optional[int] = None,
    page_offset: Optional[int] = None,
    preprocess: bool = True,
) -> List[Dict]:
    """
    从 PDF 文件中逐页提取文本。

    页码规则：
    - 自动检测目录页数 N
    - 目录页（前 N 页）：页码 = PDF页码（1, 2, ..., N）
    - 正文页（第 N+1 页起）：页码 = PDF页码 - N（即印刷页码，从 1 开始）

    参数:
        pdf_path: PDF 文件路径
        dpi: 渲染分辨率（默认 250）
        start_page: 起始页（0-based）
        end_page: 结束页（None = 最后一页）
        page_offset: 手动覆盖目录页数。None = 自动检测。
                     例：page_offset=4 → 前4页为目录，正文从第5页开始（印刷页码1）
        preprocess: 是否进行图像预处理

    返回:
        [{"page": 1, "text": "该页文本"}, ...]
    """
    import fitz
    ocr = _get_ocr()
    doc = fitz.open(str(pdf_path))
    total_pages = len(doc)

    if end_page is None:
        end_page = total_pages
    end_page = min(end_page, total_pages)

    # ---- 确定目录页数 ----
    if page_offset is not None:
        toc_page_count = page_offset
        _log.info(f"目录页数（手动）: {toc_page_count}")
    else:
        toc_page_count = _detect_toc_page_count(pdf_path, dpi, preprocess)

    _log.info(f"开始 OCR 识别 PDF: {pdf_path}")
    _log.info(f"  DPI={dpi}, 预处理={'开' if preprocess else '关'}, 目录页={toc_page_count}")
    _log.info(f"  PDF 共 {total_pages} 页，处理: {start_page + 1}-{end_page}")

    pages = []

    for i in range(start_page, end_page):
        page = doc[i]
        pdf_page_num = i + 1  # PDF 页码 (1-based)
        _log.info(f"OCR 第 {pdf_page_num}/{end_page} 页...")

        # ---- 渲染 ----
        pix = page.get_pixmap(dpi=dpi)
        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )
        if img_array.shape[2] == 4:
            img_array = img_array[:, :, :3]

        # ---- 预处理 ----
        if preprocess:
            img_array = _preprocess_image(img_array)
            if img_array.ndim == 2:
                img_array = np.stack([img_array] * 3, axis=-1)

        # ---- OCR ----
        lines = _ocr_page(img_array, ocr)

        if lines:
            text = "\n".join(t for _, t in lines)
            text = _clean_text(text)
        else:
            text = ""

        # ---- 页码计算 ----
        if pdf_page_num <= toc_page_count:
            # 目录页：使用 PDF 页码
            page_num = pdf_page_num
        else:
            # 正文页：印刷页码 = PDF页码 - 目录页数
            page_num = pdf_page_num - toc_page_count

        pages.append({
            "page": page_num,
            "text": text
        })

    doc.close()

    _log.info(f"OCR 完成: {len(pages)} 页")
    if pages:
        page_nums = [p["page"] for p in pages]
        _log.info(f"  页码范围: {min(page_nums)} - {max(page_nums)}")
        _log.info(f"  目录页: 1-{toc_page_count}, 正文页: 1-{max(page_nums)}")

    return pages


# ==================== 测试入口 ====================

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

    pdf_path = Path("data/stock_data/PDF_input/2_2023商学院学生手册正文.pdf")

    if not pdf_path.exists():
        print(f"PDF 不存在: {pdf_path}")
        sys.exit(1)

    print("=" * 60)
    print("测试：前 10 页 OCR（自动检测目录页数）")
    print("=" * 60)

    pages = extract_pdf_text(pdf_path, start_page=0, end_page=10, preprocess=True)

    print(f"\n提取 {len(pages)} 页")
    for p in pages:
        preview = p["text"][:150].replace("\n", "\\n")
        is_toc = " [目录]" if p["page"] <= 4 else ""
        print(f"\n--- 页码 {p['page']}{is_toc} (前150字) ---")
        print(preview)
