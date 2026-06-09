"""
学生手册问答处理器 — 基于 VectorStore 检索 + prompts.py 提示词 + LLM 生成结构化答案

支持的问题类型（schema）：
  - string:  开放性文本问题
  - number:  数值型问题（学分、学时等）
  - boolean: 是非判断
  - name:    单实体查询（辅导员、院长等）
  - names:   多实体列表查询（奖学金种类、处分类型等）
"""
import json
import logging
from typing import Dict, List, Optional, Literal
from pathlib import Path

from src.vector_store import VectorStore
from src.api_requests import APIProcessor
from tqdm import tqdm
import threading
import concurrent.futures
import time

_log = logging.getLogger(__name__)


class QuestionsProcessor:
    """学生手册 RAG 问答处理器。

    负责：
    1. 加载问题列表
    2. 对每个问题调用 VectorStore 检索相关文本块
    3. 构建 RAG 上下文并调用 LLM 生成结构化答案
    4. 支持并行处理、断点保存、统计输出
    """

    def __init__(
        self,
        vector_store: VectorStore,
        questions_file_path: Optional[str] = None,
        top_n_retrieval: int = 10,
        parallel_requests: int = 10,
        api_provider: Literal["openai", "ibm", "gemini", "dashscope"] = "dashscope",
        answering_model: str = "qwen-turbo-latest",
    ):
        """
        参数:
            vector_store: 已就绪的 VectorStore 实例（需先 build 或 load）
            questions_file_path: JSON 问题文件路径，每项含 question 和 schema
            top_n_retrieval: 每次检索返回的文本块数
            parallel_requests: 并行处理线程数
            api_provider: LLM 提供商
            answering_model: 使用的模型名
        """
        self.store = vector_store
        self.questions = self._load_questions(questions_file_path)
        self.top_n_retrieval = top_n_retrieval
        self.parallel_requests = parallel_requests
        self.api_provider = api_provider
        self.answering_model = answering_model
        self.openai_processor = APIProcessor(provider=api_provider)

        self.answer_details: list = []
        self.response_data: Optional[dict] = None
        self._lock = threading.Lock()

    # ==================== 问题加载 ====================

    def _load_questions(self, questions_file_path: Optional[str]) -> List[Dict[str, str]]:
        """加载问题文件，每项应包含 question 和 schema 字段。"""
        if questions_file_path is None:
            return []
        with open(questions_file_path, 'r', encoding='utf-8') as file:
            return json.load(file)

    # ==================== 检索 + RAG 上下文构建 ====================

    def _format_retrieval_results(self, retrieval_results: list) -> str:
        """将检索结果格式化为 RAG 上下文字符串。"""
        if not retrieval_results:
            return ""

        context_parts = []
        for result in retrieval_results:
            page_number = result['page']
            text = result['text']
            context_parts.append(
                f'【页码 {page_number}，相关度 {result.get("score", "N/A")}】\n"""\n{text}\n"""'
            )

        return "\n\n---\n\n".join(context_parts)

    def _validate_page_references(
        self, claimed_pages: list, retrieval_results: list,
        min_pages: int = 2, max_pages: int = 8
    ) -> list:
        """
        校验 LLM 答案中引用的页码是否真实存在于检索结果中。
        若不足最小页数，则用检索 top 结果补齐。
        """
        if claimed_pages is None:
            claimed_pages = []

        retrieved_pages = [result['page'] for result in retrieval_results]

        validated_pages = [page for page in claimed_pages if page in retrieved_pages]

        if len(validated_pages) < len(claimed_pages):
            removed_pages = set(claimed_pages) - set(validated_pages)
            print(f"Warning: 移除了 {len(removed_pages)} 个幻觉页码: {removed_pages}")

        # 不足最小页数时用检索结果补齐
        if len(validated_pages) < min_pages and retrieval_results:
            existing_pages = set(validated_pages)
            for result in retrieval_results:
                page = result['page']
                if page not in existing_pages:
                    validated_pages.append(page)
                    existing_pages.add(page)
                    if len(validated_pages) >= min_pages:
                        break

        # 超过最大页数时截断
        if len(validated_pages) > max_pages:
            print(f"页码引用从 {len(validated_pages)} 截断至 {max_pages}")
            validated_pages = validated_pages[:max_pages]

        return validated_pages

    # ==================== 核心问答 ====================

    def get_answer(self, question: str, schema: str) -> dict:
        """
        对学生手册进行单次 RAG 问答。

        参数:
            question: 用户问题
            schema: 答案类型 — 'string' | 'number' | 'boolean' | 'name' | 'names'

        返回:
            {"step_by_step_analysis": ..., "reasoning_summary": ...,
             "relevant_pages": [...], "final_answer": ...}
        """
        t0 = time.time()

        # 检查向量库是否就绪
        if not self.store.is_ready:
            raise RuntimeError("向量库未就绪，请先构建或加载。")

        # Step 1: 检索相关文本块
        _log.info(f"检索中: {question[:50]}...")
        retrieval_results = self.store.search(question, top_k=self.top_n_retrieval)

        if not retrieval_results:
            return {
                "step_by_step_analysis": "未找到相关内容",
                "reasoning_summary": "学生手册中无匹配信息",
                "relevant_pages": [],
                "final_answer": "N/A",
            }

        t1 = time.time()
        print(f"[计时] 检索耗时: {t1 - t0:.2f} 秒")

        # Step 2: 构建 RAG 上下文
        rag_context = self._format_retrieval_results(retrieval_results)
        t2 = time.time()
        print(f"[计时] 构建 RAG 上下文耗时: {t2 - t1:.2f} 秒")

        # Step 3: 调用 LLM 生成结构化答案
        answer_dict = self.openai_processor.get_answer_from_rag_context(
            question=question,
            rag_context=rag_context,
            schema=schema,
            model=self.answering_model
        )
        t3 = time.time()
        print(f"[计时] LLM 调用耗时: {t3 - t2:.2f} 秒")

        self.response_data = self.openai_processor.response_data

        # 校验页码引用
        pages = answer_dict.get("relevant_pages", [])
        validated_pages = self._validate_page_references(pages, retrieval_results)
        answer_dict["relevant_pages"] = validated_pages

        print(f"[计时] 总耗时: {t3 - t0:.2f} 秒")
        return answer_dict

    # ==================== 单问题处理 ====================

    def process_question(self, question: str, schema: str) -> dict:
        """处理单个问题：检索 + LLM 生成答案。"""
        return self.get_answer(question=question, schema=schema)

    def process_single_question(self, question: str, kind: str = "string") -> dict:
        """
        单条问题推理的便捷入口，返回结构化答案。

        参数:
            question: 问题文本
            kind: 问题类型 — 'string' | 'number' | 'boolean' | 'name' | 'names'
        """
        t0 = time.time()
        print("[计时] 开始检索与 LLM 推理 ...")
        answer_dict = self.get_answer(question=question, schema=kind)
        t1 = time.time()
        print(f"[计时] 总耗时: {t1 - t0:.2f} 秒")
        return answer_dict

    # ==================== 批量处理 ====================

    def _create_answer_detail_ref(self, answer_dict: dict, question_index: int) -> str:
        """创建答案详情的引用 ID，并存储详细内容。"""
        ref_id = f"#/answer_details/{question_index}"
        with self._lock:
            self.answer_details[question_index] = {
                "step_by_step_analysis": answer_dict.get('step_by_step_analysis'),
                "reasoning_summary": answer_dict.get('reasoning_summary'),
                "relevant_pages": answer_dict.get('relevant_pages'),
                "response_data": self.response_data,
                "self": ref_id,
            }
        return ref_id

    def _calculate_statistics(
        self, processed_questions: List[dict], print_stats: bool = False
    ) -> dict:
        """统计处理结果：总数、错误数、N/A 数、成功数。"""
        total_questions = len(processed_questions)
        error_count = sum(1 for q in processed_questions if "error" in q)
        na_count = sum(
            1 for q in processed_questions
            if q.get("answer") == "N/A"
        )
        success_count = total_questions - error_count - na_count

        if print_stats:
            print(f"\n===== 处理统计 =====")
            print(f"总问题数: {total_questions}")
            print(f"错误: {error_count} ({(error_count / total_questions) * 100:.1f}%)")
            print(f"N/A 答案: {na_count} ({(na_count / total_questions) * 100:.1f}%)")
            print(f"成功回答: {success_count} ({(success_count / total_questions) * 100:.1f}%)")
            print()

        return {
            "total_questions": total_questions,
            "error_count": error_count,
            "na_count": na_count,
            "success_count": success_count,
        }

    def _process_single_question(self, question_data: dict) -> dict:
        """处理单条问题数据，返回包含答案或错误的结果字典。"""
        question_index = question_data.get("_question_index", 0)
        question_text = question_data.get("question")
        schema = question_data.get("schema", "string")

        try:
            answer_dict = self.process_question(question_text, schema)

            if "error" in answer_dict:
                detail_ref = self._create_answer_detail_ref({
                    "step_by_step_analysis": None,
                    "reasoning_summary": None,
                    "relevant_pages": None,
                }, question_index)
                return {
                    "question": question_text,
                    "schema": schema,
                    "answer": None,
                    "error": answer_dict["error"],
                    "answer_details": {"$ref": detail_ref},
                }

            detail_ref = self._create_answer_detail_ref(answer_dict, question_index)
            return {
                "question": question_text,
                "schema": schema,
                "answer": answer_dict.get("final_answer"),
                "relevant_pages": answer_dict.get("relevant_pages", []),
                "answer_details": {"$ref": detail_ref},
            }
        except Exception as err:
            return self._handle_processing_error(question_text, schema, err, question_index)

    def _handle_processing_error(
        self, question_text: str, schema: str, err: Exception, question_index: int
    ) -> dict:
        """记录异常并返回包含错误信息的字典。"""
        import traceback
        error_message = str(err)
        tb = traceback.format_exc()
        error_ref = f"#/answer_details/{question_index}"
        error_detail = {
            "error_traceback": tb,
            "self": error_ref,
        }

        with self._lock:
            self.answer_details[question_index] = error_detail

        print(f"处理问题出错: {question_text}")
        print(f"错误类型: {type(err).__name__}")
        print(f"错误信息: {error_message}")
        print(f"完整 traceback:\n{tb}\n")

        return {
            "question": question_text,
            "schema": schema,
            "answer": None,
            "error": f"{type(err).__name__}: {error_message}",
            "answer_details": {"$ref": error_ref},
        }

    def process_questions_list(
        self,
        questions_list: List[dict],
        output_path: Optional[str] = None,
    ) -> dict:
        """
        批量处理问题列表，支持并行与断点保存。

        返回:
            {"questions": [...], "answer_details": [...], "statistics": {...}}
        """
        total_questions = len(questions_list)
        questions_with_index = [
            {**q, "_question_index": i} for i, q in enumerate(questions_list)
        ]
        self.answer_details = [None] * total_questions
        processed_questions = []
        parallel_threads = self.parallel_requests

        if parallel_threads <= 1:
            # 单线程顺序处理
            for question_data in tqdm(questions_with_index, desc="处理问题中"):
                processed_question = self._process_single_question(question_data)
                processed_questions.append(processed_question)
                if output_path:
                    self._save_progress(processed_questions, output_path)
        else:
            # 多线程并行处理
            with tqdm(total=total_questions, desc="处理问题中") as pbar:
                for i in range(0, total_questions, parallel_threads):
                    batch = questions_with_index[i: i + parallel_threads]
                    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_threads) as executor:
                        batch_results = list(executor.map(
                            self._process_single_question, batch
                        ))
                    processed_questions.extend(batch_results)

                    if output_path:
                        self._save_progress(processed_questions, output_path)
                    pbar.update(len(batch_results))

        statistics = self._calculate_statistics(processed_questions, print_stats=True)

        return {
            "questions": processed_questions,
            "answer_details": self.answer_details,
            "statistics": statistics,
        }

    def process_all_questions(
        self, output_path: str = "questions_with_answers.json"
    ) -> dict:
        """处理构造函数中加载的所有问题。"""
        return self.process_questions_list(self.questions, output_path)

    # ==================== 持久化 ====================

    def _save_progress(
        self,
        processed_questions: List[dict],
        output_path: Optional[str],
    ):
        """断点保存处理进度到 JSON 文件。"""
        if not output_path:
            return

        statistics = self._calculate_statistics(processed_questions)
        result = {
            "questions": processed_questions,
            "answer_details": self.answer_details,
            "statistics": statistics,
        }

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        debug_file = output_file.with_name(output_file.stem + "_debug" + output_file.suffix)
        with open(debug_file, 'w', encoding='utf-8') as file:
            json.dump(result, file, ensure_ascii=False, indent=2)

        # 同时保存简洁版（仅问题和答案，不含调试细节）
        simple_results = []
        for q in processed_questions:
            simple_results.append({
                "question": q.get("question"),
                "schema": q.get("schema"),
                "answer": q.get("answer"),
                "relevant_pages": q.get("relevant_pages", []),
                "error": q.get("error"),
            })

        with open(output_file, 'w', encoding='utf-8') as file:
            json.dump({
                "results": simple_results,
                "statistics": statistics,
            }, file, ensure_ascii=False, indent=2)


# ==================== CLI 测试入口 ====================

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

    from src.pipeline import create_pipeline

    # 加载学生手册向量库
    data_dir = Path(__file__).parent.parent / "data" / "stock_data"
    pipeline = create_pipeline(str(data_dir))

    if not pipeline.store.is_ready:
        print("向量库未就绪，请先运行: python -m src.pipeline")
        exit(1)

    # 示例问题列表
    sample_questions = [
        {"question": "考试纪律有哪些规定？", "schema": "string"},
        {"question": "学生是否可以申请课程免修？", "schema": "boolean"},
    ]

    processor = QuestionsProcessor(
        vector_store=pipeline.store,
        questions_file_path=None,  # 使用内置示例
        top_n_retrieval=5,
        api_provider="dashscope",
        answering_model="qwen-turbo-latest",
    )

    print("\n" + "=" * 60)
    print("学生手册智能问答 — 批量处理测试")
    print("=" * 60)

    result = processor.process_questions_list(
        sample_questions,
        output_path="data/output/sample_answers.json"
    )

    print("\n" + "=" * 60)
    print("处理完成！统计信息：")
    import pprint
    pprint.pprint(result["statistics"])
