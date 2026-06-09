"""
商学院学生手册智能问答 — CLI 入口
"""
import click
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


@click.group()
def cli():
    """📚 商学院学生手册智能问答系统 CLI"""
    pass


@cli.command()
def build():
    """构建/重建向量库：PDF解析 → 文本分块 → FAISS向量库"""
    from src.pipeline import Pipeline

    data_dir = Path.cwd() / "data" / "stock_data"
    pipeline = Pipeline(data_dir)

    click.echo("开始构建向量库...")
    pipeline.run()
    click.echo("✅ 向量库构建完成！")


@cli.command()
@click.option('--question', '-q', prompt='请输入问题', help='要提问的问题')
@click.option('--top_k', '-k', default=5, help='检索块数 (默认5)')
def ask(question, top_k):
    """单次问答：检索学生手册并回答"""
    from src.pipeline import create_pipeline
    from src.qa_engine import ask as qa_ask

    data_dir = Path.cwd() / "data" / "stock_data"
    pipeline = create_pipeline(str(data_dir))

    if not pipeline.store.is_ready:
        click.echo("❌ 向量库未就绪，请先运行: python main.py build")
        return

    result = qa_ask(question=question, store=pipeline.store, top_k=top_k)

    click.echo("\n" + "=" * 60)
    click.echo("📖 回答：")
    click.echo(result["answer"])
    click.echo("\n" + "-" * 60)
    click.echo(f"📑 参考 {len(result['references'])} 个文本块：")
    for ref in result["references"]:
        click.echo(f"  页码 {ref['page']} (相关度: {ref['score']})")


@cli.command()
def ui():
    """启动 Streamlit 可视化界面"""
    import subprocess
    import sys

    app_path = Path(__file__).parent / "app.py"
    click.echo("启动 Streamlit 界面...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)])


if __name__ == '__main__':
    cli()
