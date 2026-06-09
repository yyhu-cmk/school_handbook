"""
RAG 问答引擎 — 检索 + LLM 生成答案
"""
import os
import logging
from typing import Dict, List
import dashscope
from dashscope.api_entities.dashscope_response import Message

from .vector_store import VectorStore

_log = logging.getLogger(__name__)


# ==================== Prompt 模板 ====================

SYSTEM_PROMPT = """你是一个学生手册智能问答助手。
你的任务是基于学生手册的检索内容，准确回答用户的问题。

回答规则：
1. 只能基于提供的上下文内容作答，不得引入外部知识。
2. 如果上下文中有明确的答案，请直接引用并注明页码。
3. 如果上下文中没有相关信息，请诚实回答"学生手册中未找到相关信息"。
4. 回答时请条理清晰，分点列出关键信息。
5. 如果问题需要推理或总结，请在回答中展示推理过程。"""

USER_PROMPT_TEMPLATE = """以下是学生手册的相关内容：

{context}

---
请基于以上内容回答：
{question}"""


def build_context(retrieval_results: List[Dict]) -> str:
    """将检索结果拼接为上下文字符串"""
    parts = []
    for r in retrieval_results:
        parts.append(
            f"【页码 {r['page']}，相关度 {r['score']}】\n{r['text']}"
        )
    return "\n\n---\n\n".join(parts)


def ask(
    question: str,
    store: VectorStore,
    top_k: int = 5,
    model: str = "qwen-turbo",
    temperature: float = 0.3
) -> Dict:
    """
    对学生手册进行单次 RAG 问答。

    参数:
        question: 用户问题
        store: 已就绪的 VectorStore 实例
        top_k: 检索返回的文本块数
        model: DashScope 模型名
        temperature: LLM 温度参数

    返回:
        {
            "question": "原始问题",
            "answer": "最终回答",
            "references": [{"page": 1, "score": 0.85, "text": "..."}, ...]
        }
    """
    if not store.is_ready:
        raise RuntimeError("向量库未就绪，请先构建或加载。")

    # Step 1: 检索相关文本块
    _log.info(f"检索中: {question[:50]}...")
    results = store.search(question, top_k=top_k)

    if not results:
        return {
            "question": question,
            "answer": "学生手册中未找到相关信息。",
            "references": []
        }

    # Step 2: 构建 RAG 上下文
    context = build_context(results)

    # Step 3: 调用 LLM 生成答案
    _log.info("调用 LLM 生成答案...")
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY 未设置")
    dashscope.api_key = api_key

    response = dashscope.Generation.call(
        model=model,
        temperature=temperature,
        messages=[
            Message(role="system", content=SYSTEM_PROMPT),
            Message(role="user", content=USER_PROMPT_TEMPLATE.format(
                context=context, question=question
            ))
        ],
        result_format='message'
    )

    # 兼容 DashScope 不同版本的返回值格式
    _log.info(f"LLM 响应类型: {type(response)}, 前200字符: {str(response)[:200]}")

    if response is None:
        raise RuntimeError("DashScope LLM API 返回 None，请检查 API Key 和模型可用性")

    if hasattr(response, 'output') and response.output is not None and hasattr(response.output, 'choices') and response.output.choices:
        answer = response.output.choices[0].message.content
    elif isinstance(response, dict) and response.get('output') and response['output'].get('choices'):
        answer = response['output']['choices'][0]['message']['content']
    elif hasattr(response, 'code') or (isinstance(response, dict) and 'code' in response):
        code = response.code if hasattr(response, 'code') else response.get('code', '')
        msg = response.message if hasattr(response, 'message') else response.get('message', '')
        raise RuntimeError(f"DashScope API 错误: code={code}, message={msg}")
    else:
        raise RuntimeError(f"DashScope LLM API 返回格式异常: {str(response)[:500]}")

    # 构建引用信息
    references = [
        {"page": r["page"], "score": r["score"], "text": r["text"][:200]}
        for r in results
    ]

    return {
        "question": question,
        "answer": answer.strip(),
        "references": references
    }


if __name__ == "__main__":
    from pathlib import Path
    from dotenv import load_dotenv
    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    from .vector_store import VectorStore

    store = VectorStore()
    faiss_path = Path("data/stock_data/output/handbook.faiss")

    if faiss_path.exists():
        store.load(faiss_path)
        result = ask("考试纪律有哪些规定？", store)
        print(f"\n问题: {result['question']}")
        print(f"\n答案:\n{result['answer']}")
        print(f"\n参考 ({len(result['references'])} 条):")
        for ref in result['references']:
            print(f"  页码 {ref['page']} (分数 {ref['score']})")
    else:
        print("向量库尚未构建，请先运行 pipeline.py")
