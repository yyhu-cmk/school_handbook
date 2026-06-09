"""
嵌入向量服务 — 调用 DashScope text-embedding-v1 生成文本向量
"""
import os
import time
import logging
from typing import List, Union
from tenacity import retry, wait_fixed, stop_after_attempt
import dashscope
from dashscope import TextEmbedding

_log = logging.getLogger(__name__)

# 批次大小限制（DashScope 单次最多 25 条）
MAX_BATCH_SIZE = 25


def init_dashscope():
    """初始化 DashScope API Key"""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY 环境变量未设置！请在 .env 文件中配置。")
    dashscope.api_key = api_key


@retry(wait=wait_fixed(5), stop=stop_after_attempt(3))
def _call_embedding_batch(texts: List[str]) -> List[List[float]]:
    """调用 DashScope API 获取一批文本的嵌入向量"""
    if not texts:
        return []

    # 过滤空字符串并截断过长文本
    cleaned = []
    for t in texts:
        t = t.strip()
        if t:
            # DashScope text-embedding-v1 单条最大 2048 token，约 3000 字
            cleaned.append(t[:2048])

    if not cleaned:
        return []

    resp = TextEmbedding.call(
        model=TextEmbedding.Models.text_embedding_v1,
        input=cleaned
    )

    if resp is None:
        raise RuntimeError("DashScope Embedding API 返回 None，请检查 API Key 是否有效")

    # 兼容 DashScope 返回的 dict 和对象两种格式
    output = resp.get('output') if isinstance(resp, dict) else getattr(resp, 'output', None)

    if output is None:
        raise RuntimeError(f"DashScope Embedding API output 为空: {str(resp)[:300]}")

    # 尝试获取 embeddings 列表
    embeddings_list = output.get('embeddings') if isinstance(output, dict) else getattr(output, 'embeddings', None)

    if embeddings_list:
        result = []
        for emb in embeddings_list:
            vec = emb.get('embedding') if isinstance(emb, dict) else getattr(emb, 'embedding', None)
            if vec is None:
                raise RuntimeError(f"DashScope 返回空 embedding")
            result.append(vec)
        return result

    # 单条 embedding
    single_emb = output.get('embedding') if isinstance(output, dict) else getattr(output, 'embedding', None)
    if single_emb:
        return [single_emb]

    raise RuntimeError(f"DashScope embedding API 返回格式异常: {str(resp)[:500]}")


def get_embeddings(texts: List[str]) -> List[List[float]]:
    """
    获取多条文本的嵌入向量（自动分批）。

    参数:
        texts: 文本列表

    返回:
        向量列表，每个向量为 float 列表
    """
    init_dashscope()
    all_embeddings = []
    total = len(texts)

    for i in range(0, total, MAX_BATCH_SIZE):
        batch = texts[i:i + MAX_BATCH_SIZE]
        _log.info(f"Embedding 批次 {i // MAX_BATCH_SIZE + 1}: {len(batch)} 条文本")
        start = time.time()
        embeddings = _call_embedding_batch(batch)
        elapsed = time.time() - start
        _log.info(f"  耗时 {elapsed:.1f}s")
        all_embeddings.extend(embeddings)
        # 批次间短暂停顿，避免触发限流
        if i + MAX_BATCH_SIZE < total:
            time.sleep(0.3)

    return all_embeddings


def get_single_embedding(text: str) -> List[float]:
    """获取单条文本的嵌入向量"""
    return get_embeddings([text])[0]


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    emb = get_single_embedding("这是一段测试文本")
    print(f"向量维度: {len(emb)}")
    print(f"前 5 个值: {emb[:5]}")
