"""
文本分块器 — 将提取的 PDF 文本切分为适合 RAG 检索的语义块
"""
from typing import List, Dict
import re


def split_into_chunks(
    pages: List[Dict],
    max_chunk_size: int = 500,
    overlap_size: int = 50
) -> List[Dict]:
    """
    将按页组织的文本切分为固定大小的块，保留页码信息。

    分块策略:
    1. 先按段落（双换行）切分
    2. 段落过长时按句子（。！？\n）切分
    3. 句子仍然过长时按固定窗口滑动切分

    参数:
        pages: pdf_reader 返回的页面列表
        max_chunk_size: 每块最大字符数 (默认 500)
        overlap_size: 相邻块重叠字符数 (默认 50)

    返回:
        [{"chunk_id": 0, "text": "...", "page": 1, "char_count": 300}, ...]
    """
    chunks = []
    chunk_id = 0

    for page in pages:
        page_num = page["page"]
        page_text = page["text"]

        # Step 1: 按段落切分
        paragraphs = _split_by_paragraph(page_text)

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(para) <= max_chunk_size:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": para,
                    "page": page_num,
                    "char_count": len(para)
                })
                chunk_id += 1
            else:
                # Step 2: 长段落按句子切分
                sentences = _split_by_sentence(para)

                current_chunk = ""
                for sent in sentences:
                    sent = sent.strip()
                    if not sent:
                        continue

                    if len(sent) > max_chunk_size:
                        # 先把当前积累的 chunk 输出
                        if current_chunk.strip():
                            chunks.append({
                                "chunk_id": chunk_id,
                                "text": current_chunk.strip(),
                                "page": page_num,
                                "char_count": len(current_chunk.strip())
                            })
                            chunk_id += 1
                            current_chunk = ""

                        # Step 3: 滑动窗口切分超长句子
                        for i in range(0, len(sent), max_chunk_size - overlap_size):
                            sub = sent[i:i + max_chunk_size]
                            chunks.append({
                                "chunk_id": chunk_id,
                                "text": sub.strip(),
                                "page": page_num,
                                "char_count": len(sub.strip())
                            })
                            chunk_id += 1
                    elif len(current_chunk) + len(sent) + 1 > max_chunk_size:
                        if current_chunk.strip():
                            chunks.append({
                                "chunk_id": chunk_id,
                                "text": current_chunk.strip(),
                                "page": page_num,
                                "char_count": len(current_chunk.strip())
                            })
                            chunk_id += 1
                        current_chunk = sent
                    else:
                        if current_chunk:
                            current_chunk += "\n" + sent
                        else:
                            current_chunk = sent

                if current_chunk.strip():
                    chunks.append({
                        "chunk_id": chunk_id,
                        "text": current_chunk.strip(),
                        "page": page_num,
                        "char_count": len(current_chunk.strip())
                    })
                    chunk_id += 1

    return chunks


def _split_by_paragraph(text: str) -> List[str]:
    """按双换行切分段落"""
    paragraphs = re.split(r'\n\s*\n|\r\n\s*\r\n', text)
    return [p for p in paragraphs if p.strip()]


def _split_by_sentence(text: str) -> List[str]:
    """按中文标点切分句子"""
    parts = re.split(r'(?<=[。！？；\n])', text)
    return [p for p in parts if p.strip()]


if __name__ == "__main__":
    from pathlib import Path
    from pdf_reader import extract_pdf_text

    pdf_path = Path("data/stock_data/PDF_input/2_2023商学院学生手册正文.pdf")
    pages = extract_pdf_text(pdf_path)
    chunks = split_into_chunks(pages)

    print(f"\n共生成 {len(chunks)} 个文本块")
    if chunks:
        print(f"\n--- 第 1 块 ---")
        print(f"页码: {chunks[0]['page']}, 字符数: {chunks[0]['char_count']}")
        print(chunks[0]['text'][:300])
