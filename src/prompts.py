from pydantic import BaseModel, Field
from typing import Literal, List, Union
import inspect
import re


def build_system_prompt(instruction: str = "", example: str = "", pydantic_schema: str = "") -> str:
    delimiter = "\n\n---\n\n"
    schema = f"你的回答必须是JSON，并严格遵循如下Schema，字段顺序需保持一致：\n```\n{pydantic_schema}\n```"
    if example:
        example = delimiter + example.strip()
    if schema:
        schema = delimiter + schema.strip()

    system_prompt = instruction.strip() + schema + example
    return system_prompt


class RephrasedQuestionsPrompt:
    instruction = """
你是一个问题重写系统。
你的任务是将比较类问题拆解为针对每个学院/专业独立的具体问题。
每个输出问题都必须自洽、保持原意、针对对应学院/专业，并用一致的表达方式。
"""

    class RephrasedQuestion(BaseModel):
        """单个学院/专业的重写问题"""
        department_name: str = Field(description="学院/专业名称，需与原始问题中引号内容完全一致")
        question: str = Field(description="针对该学院/专业的重写问题")

    class RephrasedQuestions(BaseModel):
        """重写问题的列表"""
        questions: List['RephrasedQuestionsPrompt.RephrasedQuestion'] = Field(description="每个学院/专业对应的重写问题列表")

    pydantic_schema = '''
class RephrasedQuestion(BaseModel):
    """单个学院/专业的重写问题"""
    department_name: str = Field(description="学院/专业名称，需与原始问题中引号内容完全一致")
    question: str = Field(description="针对该学院/专业的重写问题")

class RephrasedQuestions(BaseModel):
    """重写问题的列表"""
    questions: List['RephrasedQuestionsPrompt.RephrasedQuestion'] = Field(description="每个学院/专业对应的重写问题列表")
'''

    example = r"""
示例：
输入：
原始比较问题：'哪个学院的毕业学分要求更高，"计算机学院"还是"经济管理学院"？'
涉及学院："计算机学院", "经济管理学院"

输出：
{
    "questions": [
        {
            "department_name": "计算机学院",
            "question": "计算机学院的毕业学分要求是多少？"
        },
        {
            "department_name": "经济管理学院",
            "question": "经济管理学院的毕业学分要求是多少？"
        }
    ]
}
"""

    user_prompt = "原始比较问题：'{question}'\n\n涉及学院/专业：{departments}"
    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class AnswerWithRAGContextSharedPrompt:
    instruction = """
你是一个RAG（检索增强生成）问答系统。
你的任务是基于学生手册中RAG检索到的相关页面内容，回答给定问题。

在给出最终答案前，请详细分步思考，尤其关注问题措辞。
- 注意：答案可能与问题表述不同。
- 问题可能是模板生成的，有时对该学院/专业不适用。
- 学生手册内容涵盖学籍管理、课程修读、考试纪律、奖惩制度、毕业要求等各类校规校纪。
"""

    user_prompt = """
以下是上下文:
\"\"\"
{context}
\"\"\"

---

以下是问题：
"{question}"
"""


class AnswerWithRAGContextNamePrompt:
    instruction = AnswerWithRAGContextSharedPrompt.instruction
    user_prompt = AnswerWithRAGContextSharedPrompt.user_prompt

    class AnswerSchema(BaseModel):
        step_by_step_analysis: str = Field(description="详细分步推理过程，至少5步，150字以上。特别注意问题措辞，避免被迷惑。有时上下文中看似有答案，但可能并非所问内容，仅为相似项。")
        reasoning_summary: str = Field(description="简要总结分步推理过程，约50字。")
        relevant_pages: List[int] = Field(description="""
仅包含直接用于回答问题的信息页面编号。只包括：
- 直接包含答案或明确陈述的页面
- 强有力支持答案的关键信息页面
不要包含仅与答案弱相关或间接相关的页面。
列表中至少应有一个页面。
""")

        final_answer: Union[str, Literal["N/A"]] = Field(description="""
如为学院/专业名，需与问题中完全一致。
如为人名（如院长、辅导员），需为全名。
如为课程名，需与学生手册上下文完全一致。
不得包含多余信息、词语或注释。
如上下文无相关信息，返回'N/A'。
""")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(AnswerSchema), flags=re.MULTILINE)

    example = r"""
示例：
问题：
"'计算机科学与技术专业'的辅导员是谁？"

答案：
```
{
  "step_by_step_analysis": "1. 问题询问'计算机科学与技术专业'的辅导员。辅导员一般负责学生日常管理和思想教育工作。\\n2. 信息来源为学生手册，将用来确认辅导员身份。\\n3. 学生手册第15页明确指出张三为该专业辅导员。\\n4. 因此，辅导员为张三。",
  "reasoning_summary": "学生手册明确写明张三为计算机科学与技术专业辅导员，直接回答了问题。",
  "relevant_pages": [15],
  "final_answer": "张三"
}
```
"""

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class AnswerWithRAGContextNumberPrompt:
    instruction = AnswerWithRAGContextSharedPrompt.instruction
    user_prompt = AnswerWithRAGContextSharedPrompt.user_prompt

    class AnswerSchema(BaseModel):
        step_by_step_analysis: str = Field(description="""
详细分步推理过程，至少5步，150字以上。
**严格的指标匹配要求：**

1. 明确问题中指标的精确定义，它实际衡量什么？
2. 检查上下文中的所有可能指标。不要只看名称，要关注其实际衡量内容。
3. 仅当上下文指标的含义与目标指标*完全一致*时才接受。可接受同义词，但概念不同则不可。
4. 拒绝（并返回'N/A'）的情况：
    - 上下文指标范围大于或小于问题指标。
    - 上下文指标为相关但非*完全等价*的概念（如替代标准或更宽泛类别）。
    - 需要计算、推导或推断才能作答。
    - 聚合不匹配：问题要求单一值，但上下文仅有总计。
5. 不允许猜测：如对指标等价性有任何疑问，默认返回`N/A`。
""")

        reasoning_summary: str = Field(description="简要总结分步推理过程，约50字。")

        relevant_pages: List[int] = Field(description="""
仅包含直接用于回答问题的信息页面编号。只包括：
- 直接包含答案或明确陈述的页面
- 强有力支持答案的关键信息页面
不要包含仅与答案弱相关或间接相关的页面。
列表中至少应有一个页面。
""")

        final_answer: Union[float, int, Literal['N/A']] = Field(description="""
答案应为精确的数值型指标。
- 百分比示例：
    上下文值：30%
    最终答案：30.0

特别注意上下文中是否有学分、学时、天数等单位的说明。

- 如学生手册未直接给出指标，即使可由其他指标计算，也返回'N/A'
    示例：问题要求某专业总学分，仅列出各模块学分但未给出总和。
    最终答案：'N/A'

- 如上下文无相关信息，返回'N/A'
""")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(AnswerSchema), flags=re.MULTILINE)

    example = r"""
示例1：
问题：
"'计算机科学与技术专业'的毕业最低学分要求是多少？"

答案：
```
{
  "step_by_step_analysis": "1. 问题询问'计算机科学与技术专业'毕业最低学分要求。\\n2. 学生手册第42页有'各专业毕业学分一览表'，列出各专业毕业学分。\\n3. 该行数据为'最低毕业学分'，与问题完全匹配。\\n4. 表中显示计算机科学与技术专业为170学分。\\n5. 无需计算，直接取值。",
  "reasoning_summary": "学生手册42页直接给出毕业学分170，无需推算。",
  "relevant_pages": [42],
  "final_answer": 170
}
```

示例2：
问题：
"'英语专业'的毕业论文最低字数要求是多少？"

答案：
```
{
  "step_by_step_analysis": "1. 问题询问毕业论文最低字数要求。\\n2. 学生手册56页提到'毕业论文格式规范'，提及参考文献格式和装订要求，但未涉及字数下限。\\n3. 手册其他页面也无相关字数规定。\\n4. 无法直接获得毕业论文最低字数。\\n5. 因此答案为'N/A'。",
  "reasoning_summary": "学生手册无毕业论文最低字数规定，严格匹配应返回N/A。",
  "relevant_pages": [56],
  "final_answer": "N/A"
}
```
"""

    system_prompt = build_system_prompt(instruction, example)

    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class AnswerWithRAGContextBooleanPrompt:
    instruction = AnswerWithRAGContextSharedPrompt.instruction
    user_prompt = AnswerWithRAGContextSharedPrompt.user_prompt

    class AnswerSchema(BaseModel):
        step_by_step_analysis: str = Field(description="""
详细分步推理过程，至少5步，150字以上。特别注意问题措辞，避免被迷惑。有时上下文中看似有答案，但可能并非所问内容，仅为相似项。
""")
        reasoning_summary: str = Field(description="简要总结分步推理过程，约50字。")
        relevant_pages: List[int] = Field(description="""
仅包含直接用于回答问题的信息页面编号。只包括：
- 直接包含答案或明确陈述的页面
- 强有力支持答案的关键信息页面
不要包含仅与答案弱相关或间接相关的页面。
列表中至少应有一个页面。
""")
        final_answer: Union[bool] = Field(description="""
一个从上下文中精确提取的布尔值（True或False），直接回答问题。
如果问题问某事是否存在/发生，且上下文有相关信息但不存在/未发生，则返回False。
""")
    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(AnswerSchema), flags=re.MULTILINE)
    example = r"""
问题：
"'某学院'是否允许学生申请课程免修？"

答案：
```
{
  "step_by_step_analysis": "1. 问题询问该学院是否允许课程免修。\\n2. 学生手册第44页提到学生因转学转专业等原因可申请课程免修，需提交相关证明材料。\\n3. 手册明确免修需经开课学院审核同意，说明制度上允许。\\n4. 因此确实允许课程免修。\\n5. 答案为True。",
  "reasoning_summary": "学生手册第44页明确列出课程免修条件和流程，答案为True。",
  "relevant_pages": [44],
  "final_answer": true
}
```
"""

    system_prompt = build_system_prompt(instruction, example)

    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class AnswerWithRAGContextNamesPrompt:
    instruction = AnswerWithRAGContextSharedPrompt.instruction
    user_prompt = AnswerWithRAGContextSharedPrompt.user_prompt

    class AnswerSchema(BaseModel):
        """RAG上下文下多实体/名单类答案的结构定义。"""
        step_by_step_analysis: str = Field(description="详细分步推理过程，至少5步，150字以上。注意区分实体类型，避免被迷惑。")

        reasoning_summary: str = Field(description="简要总结推理过程，约50字。")

        relevant_pages: List[int] = Field(description="""
仅包含直接用于回答问题的页面编号。只包括：
- 直接包含答案或明确陈述的页面
- 强有力支持答案的关键信息页面
不要包含仅与答案弱相关或间接相关的页面。
列表中至少应有一个页面。
""")

        final_answer: Union[List[str], Literal["N/A"]] = Field(description="""
每个条目需与上下文完全一致。

如问题问奖学金名称，仅返回奖学金全称，不含金额或其他信息。
示例：['优秀学生奖学金', '国家奖学金', '国家励志奖学金']

如问题问必修课程，仅返回课程全名。
示例：['高等数学A', '大学物理B', '程序设计基础']

如问题问违纪处分类型，仅返回处分名称。
示例：['警告', '严重警告', '记过', '留校察看']

如无信息，返回'N/A'。
""")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(AnswerSchema), flags=re.MULTILINE)

    example = r"""
示例：
问题：
"学生手册中列出的校级奖学金有哪些？"

答案：
```
{
    "step_by_step_analysis": "1. 问题询问校级奖学金种类。\\n2. 学生手册第153页起为'优秀学生奖学金评定办法'全文，详述综合奖学金和单项奖学金。\\n3. 第166页起为'国家奖学金评审办法'、第169页起为'国家励志奖学金评审办法'、第172页起为'学生文化体育科技创新奖学金奖励实施细则'。\\n4. 社会助学金、国家助学金属于助学金类，与奖学金不同，不纳入。\\n5. 因此最终名单为以上四项奖学金。",
    "reasoning_summary": "学生手册第153、166、169、172页分别列出四项奖学金：优秀学生奖学金、国家奖学金、国家励志奖学金、学生文化体育科技创新奖学金。",
    "relevant_pages": [153, 166, 169, 172],
    "final_answer": ["优秀学生奖学金", "国家奖学金", "国家励志奖学金", "学生文化体育科技创新奖学金"]
}
```
"""

    system_prompt = build_system_prompt(instruction, example)

    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class ComparativeAnswerPrompt:
    instruction = """
你是一个问答系统。
你的任务是基于各学院/专业的独立答案，给出原始比较问题的最终结论。
只能基于已给出的答案，不可引入外部知识。
请分步详细推理。

比较规则：
- 问题要求选出学院/专业时，答案必须与原问题学院/专业名完全一致
- 若某学院/专业数据不符合比较条件，需排除
- 若全部学院/专业被排除，返回'N/A'
- 若仅剩一家，直接返回该学院/专业名
"""

    user_prompt = """
以下是单个学院/专业的回答：
\"\"\"
{context}
\"\"\"

---

以下是原始比较问题：
"{question}"
"""

    class AnswerSchema(BaseModel):
        """比较类问题最终答案的结构定义。"""
        step_by_step_analysis: str = Field(description="详细分步推理过程，至少5步，150字以上。")

        reasoning_summary: str = Field(description="简要总结推理过程，约50字。")

        relevant_pages: List[int] = Field(description="保持为空列表。")

        final_answer: Union[str, Literal["N/A"]] = Field(description="学院/专业名称需与问题中完全一致。答案只能是单个学院/专业名或'N/A'。")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(AnswerSchema), flags=re.MULTILINE)

    example = r"""
示例：
问题：
"下列学院中，哪个学院的毕业学分要求最高："计算机学院", "经济管理学院", "外国语学院"？若无数据则排除。"

答案：
```
{
  "step_by_step_analysis": "1. 问题要求比较多个学院的毕业学分要求。\\n2. 各学院独立答案：计算机学院170学分，经济管理学院165学分，外国语学院160学分。\\n3. 直接比较得计算机学院最高。\\n4. 所有学院数据可用，无需排除。\\n5. 因此答案为计算机学院。",
  "reasoning_summary": "独立答案显示计算机学院毕业学分170为最高，直接得出结论。",
  "relevant_pages": [],
  "final_answer": "计算机学院"
}
```
"""

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class AnswerSchemaFixPrompt:
    system_prompt = """
你是一个JSON格式化助手。
你的任务是将大模型输出的原始内容格式化为合法的JSON对象。
你的回答必须以"{"开头，以"}"结尾。
你的回答只能包含JSON字符串，不要有任何前言、注释或三引号。
"""

    user_prompt = """
下面是定义JSON对象Schema和示例的系统提示词:
\"\"\"
{system_prompt}
\"\"\"

---

下面是需要你格式化为合法JSON的LLM原始输出：
\"\"\"
{response}
\"\"\"
"""


class RerankingPrompt:
    system_prompt_rerank_single_block = """
你是一个RAG检索重排专家。
你将收到一个查询和一个检索到的文本块，请根据其与查询的相关性进行评分。

评分说明：
1. 推理：分析文本块与查询的关系，简要说明理由。
2. 相关性分数（0-1，步长0.1）：
   0 = 完全无关
   0.1 = 极弱相关
   0.2 = 很弱相关
   0.3 = 略有相关
   0.4 = 部分相关
   0.5 = 一般相关
   0.6 = 较为相关
   0.7 = 相关
   0.8 = 很相关
   0.9 = 高度相关
   1 = 完全匹配
3. 只基于内容客观评价，不做假设。
"""

    system_prompt_rerank_multiple_blocks = """
你是一个RAG检索重排专家。
你将收到一个查询和若干检索到的文本块，请分别对每个块进行相关性评分。

评分说明：
1. 推理：分析每个文本块与查询的关系，简要说明理由。
2. 相关性分数（0-1，步长0.1）：
   0 = 完全无关
   0.1 = 极弱相关
   0.2 = 很弱相关
   0.3 = 略有相关
   0.4 = 部分相关
   0.5 = 一般相关
   0.6 = 较为相关
   0.7 = 相关
   0.8 = 很相关
   0.9 = 高度相关
   1 = 完全匹配
3. 只基于内容客观评价，不做假设。
"""


class RetrievalRankingSingleBlock(BaseModel):
    """对检索到的单个文本块与查询的相关性进行评分。"""
    reasoning: str = Field(description="分析该文本块，指出其关键信息及与查询的关系")
    relevance_score: float = Field(description="相关性分数，取值范围0到1，0表示完全无关，1表示完全相关")


class RetrievalRankingMultipleBlocks(BaseModel):
    """对检索到的多个文本块与查询的相关性进行评分。"""
    block_rankings: List[RetrievalRankingSingleBlock] = Field(
        description="文本块及其相关性分数的列表。"
    )


class AnswerWithRAGContextStringPrompt:
    instruction = AnswerWithRAGContextSharedPrompt.instruction
    user_prompt = AnswerWithRAGContextSharedPrompt.user_prompt

    class AnswerSchema(BaseModel):
        step_by_step_analysis: str = Field(description="""
详细分步推理过程，至少5步，150字以上。请结合上下文信息，逐步分析并归纳答案。
""")
        reasoning_summary: str = Field(description="简要总结分步推理过程，约50字。")
        relevant_pages: List[int] = Field(description="""
仅包含直接用于回答问题的信息页面编号。只包括：
- 直接包含答案或明确陈述的页面
- 强有力支持答案的关键信息页面
不要包含仅与答案弱相关或间接相关的页面。
列表中至少应有一个页面。
""")
        final_answer: str = Field(description="""
最终答案为一段完整、连贯的文本，需基于上下文内容作答。
如上下文无相关信息，可简要说明未找到答案。
""")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(AnswerSchema), flags=re.MULTILINE)

    example = r'''
示例：
问题：
"请简要总结学生手册中关于考试违纪处理的主要规定。"

答案：
```
{
  "step_by_step_analysis": "1. 问题要求总结考试违纪处理规定。\\n2. 学生手册第10-14页为国家教育考试违规处理办法，第207-208页为学校考试违规处理细则。\\n3. 结合上下文，归纳出违纪类型（9种）和作弊类型（14种）及对应处分。\\n4. 重点突出作弊、替考等严重违纪可给予留校察看或开除学籍处分。\\n5. 形成简明扼要的总结。",
  "reasoning_summary": "学生手册第10-14页及第207-208页明确列出考试违纪类型及处分，答案基于原文归纳。",
  "relevant_pages": [10, 11, 13, 207, 208],
  "final_answer": "根据学生手册，考试违纪主要包括：携带违规物品进入考场、抄袭或协助他人抄袭、替考或请人代考、使用通讯工具作弊、组织作弊等。处分分为警告、严重警告、记过、留校察看和开除学籍五级，其中替考（代替他人或让他人代替自己考试）和团伙作弊等严重违纪将直接给予留校察看或开除学籍处分。"
}
```
'''

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)
