"""
商学院学生手册智能问答系统 — Streamlit 界面
"""
import sys
from pathlib import Path

# 确保 src 目录在 path 中
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from src.pipeline import create_pipeline
from src.qa_engine import ask

# ==================== 页面配置 ====================
st.set_page_config(
    page_title="商学院学生手册 - 智能问答",
    page_icon="📚",
    layout="wide"
)

# ==================== 加载 Pipeline ====================
@st.cache_resource
def load_agent():
    """加载向量库（缓存，只加载一次）"""
    data_dir = Path(__file__).parent / "data" / "stock_data"
    pipeline = create_pipeline(str(data_dir))
    if not pipeline.store.is_ready:
        st.error("向量库未就绪！请先运行: python src/pipeline.py")
        st.stop()
    return pipeline

# ==================== 顶部标题栏 ====================
st.markdown("""
<div style='background: linear-gradient(90deg, #1a5276 0%, #2e86c1 100%); padding: 24px 0; border-radius: 12px; text-align: center; margin-bottom: 24px;'>
    <h2 style='color: white; margin: 0;'>📚 商学院学生手册智能问答系统</h2>
    <div style='color: rgba(255,255,255,0.85); font-size: 16px; margin-top: 8px;'>
        基于 RAG 检索增强生成 | 2023商学院学生手册 | DashScope Qwen-Turbo
    </div>
</div>
""", unsafe_allow_html=True)

# ==================== 初始化 ====================
pipeline = load_agent()

# ==================== 侧边栏 ====================
with st.sidebar:
    st.header("⚙️ 设置")
    top_k = st.slider("检索块数", min_value=1, max_value=10, value=5, help="每次检索返回的文本块数量")
    temperature = st.slider("回答温度", min_value=0.0, max_value=1.0, value=0.3, step=0.1,
                            help="越高越有创造性，越低越严谨")

    st.divider()
    st.caption(f"📄 文档: 2023商学院学生手册")
    st.caption(f"📊 文本块: {len(pipeline.chunks or [])} 个")
    st.caption(f"🔍 模型: Qwen-Turbo")

    st.divider()
    if st.button("🔄 清除对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ==================== 主内容区 ====================
# 初始化消息历史
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 输入框
if question := st.chat_input("请输入您关于学生手册的问题..."):
    # 显示用户问题
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # 生成回答
    with st.chat_message("assistant"):
        with st.spinner("正在检索学生手册..."):
            try:
                result = ask(
                    question=question,
                    store=pipeline.store,
                    top_k=top_k,
                    temperature=temperature
                )

                # 显示答案
                st.markdown(result["answer"])

                # 显示引用来源
                if result["references"]:
                    with st.expander("📖 查看引用的原文出处"):
                        for i, ref in enumerate(result["references"], 1):
                            st.markdown(f"**引用 {i}** — 页码 {ref['page']}（相关度: {ref['score']}）")
                            st.text(ref["text"][:500])
                            if i < len(result["references"]):
                                st.divider()

                st.session_state.messages.append({"role": "assistant", "content": result["answer"]})

            except Exception as e:
                error_msg = f"❌ 处理出错: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# ==================== 底部提示 ====================
st.markdown("---")
st.caption("💡 提示: 本系统基于学生手册原文内容回答，回答准确性取决于手册中是否有相关信息。")
