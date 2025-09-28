import streamlit as st
from main import run_agentic_rag
from main_rag import run_simple_rag
from simple_llm import run_simple_llm
import os

st.set_page_config(
    page_title="AgenticRAG Demo",
    page_icon="🤖",
    layout="wide"
)

st.title("AgenticRAG Demo")
st.markdown("""
このデモでは、3つの異なる応答方式を体験できます：

1. **通常のLLM**: RAGを使用せず、OpenAI APIに直接質問します。
2. **通常のRAG**: 文書検索と回答生成を組み合わせた基本的なRAGを使用します。
3. **AgenticRAG**: 複数回の検索と検証を行う高度なRAGシステムを使用します。

同じ質問を異なる方式で試してみて、その違いを観察してください。
""")

# OpenAI APIキーの入力
api_key = st.sidebar.text_input("OpenAI API Key", type="password")
if api_key:
    os.environ["OPENAI_API_KEY"] = api_key

# モデル選択
model_options = {
    "GPT-5": "gpt-5",
    "GPT-4": "gpt-4",
    "GPT-3.5 Turbo": "gpt-3.5-turbo"
}
selected_model = st.sidebar.selectbox(
    "AIモデルを選択",
    list(model_options.keys()),
    index=0,  # GPT-5をデフォルトに設定
    help="使用するOpenAIのモデルを選択してください。"
)
model_name = model_options[selected_model]

# 質問入力
question = st.text_input("質問を入力してください（例：LangGraphとは何ですか？）")

# 応答タイプの選択
response_type = st.radio(
    "応答タイプを選択",
    ["通常のLLM", "通常のRAG", "AgenticRAG"],
    help="""
    通常のLLM: RAGを使用せず、OpenAI APIに直接質問します。
    通常のRAG: 単純な検索と回答を行います。
    AgenticRAG: 必要に応じて複数回の検索を行い、より詳細な回答を生成します。
    """
)

if st.button("実行", disabled=not api_key):
    if not question:
        st.warning("質問を入力してください。")
    else:
        try:
            st.markdown("### 入力された質問:")
            st.info(question)
            
            # ストリーミング出力用のプレースホルダー
            process_placeholder = st.empty()
            result_placeholder = st.empty()
            
            if response_type == "通常のLLM":
                from simple_llm import run_simple_llm
                
                with process_placeholder.container():
                    st.markdown("### 処理プロセス:")
                    progress_text = st.empty()
                    
                    # プロセスの段階的表示
                    progress_text.markdown("1. 質問を受け付けました ✓")
                    progress_text.markdown("1. 質問を受け付けました ✓\n2. プロンプトを生成中...")
                    progress_text.markdown("1. 質問を受け付けました ✓\n2. プロンプトを生成しました ✓\n3. OpenAI APIに問い合わせ中...")
                    
                    # 実際の処理実行
                    answer = run_simple_llm(question, model_name)
                    
                    # 完了状態の表示
                    progress_text.markdown(
                        "1. 質問を受け付けました ✓\n"
                        "2. プロンプトを生成しました ✓\n"
                        "3. OpenAI APIからの応答を受信 ✓\n"
                        "4. 回答の生成が完了しました ✓"
                    )
                
                with result_placeholder.container():
                    st.markdown("### 回答:")
                    st.success(answer)

            elif response_type == "通常のRAG":
                from main_rag import run_simple_rag
                
                with process_placeholder.container():
                    st.markdown("### 処理プロセス:")
                    progress_text = st.empty()
                    context_text = st.empty()
                    
                    # プロセスの段階的表示
                    progress_text.markdown("1. 質問を受け付けました ✓")
                    progress_text.markdown("1. 質問を受け付けました ✓\n2. 関連文書を検索中...")
                    
                    # 実際の処理実行（プロセス情報も取得）
                    answer, process_info = run_simple_rag(question, model_name, return_process=True)
                    
                    # コンテキスト情報の表示
                    if process_info.get("context"):
                        context_text.markdown("### 参照したコンテキスト:")
                        for i, ctx in enumerate(process_info["context"], 1):
                            st.info(f"参考文献 {i}:\n{ctx}")
                    
                    # 完了状態の表示
                    progress_text.markdown(
                        "1. 質問を受け付けました ✓\n"
                        "2. 関連文書の検索が完了しました ✓\n"
                        "3. プロンプトへの情報統合が完了 ✓\n"
                        "4. 回答の生成が完了しました ✓"
                    )
                
                with result_placeholder.container():
                    st.markdown("### 最終的な回答:")
                    st.success(answer)
                    
            else:  # AgenticRAG
                from main import run_agentic_rag, agentic_rag
                
                with process_placeholder.container():
                    st.markdown("### 処理プロセスと思考の流れ:")
                    process_text = st.empty()
                    
                    # プロセス更新用のコールバック関数
                    def update_process(text):
                        current_text = process_text.text or ""
                        process_text.markdown(f"```\n{current_text}\n{text}\n```")
                    
                    # 実際の処理実行と回答の取得（コールバック付き）
                    answer = run_agentic_rag(question, model_name, callback=update_process)
                    
                    with result_placeholder.container():
                        st.markdown("### 最終的な回答:")
                        st.success(answer)
                        
        except Exception as e:
            st.error(f"エラーが発生しました: {str(e)}")

st.sidebar.markdown("""
### 使い方
1. OpenAI API Keyを入力
2. 質問を入力
3. RAGタイプを選択
4. 実行ボタンをクリック
""")
