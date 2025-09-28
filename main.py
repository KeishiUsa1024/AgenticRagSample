import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
import langgraph
from langgraph.graph import END, StateGraph
from langchain.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage
from langchain.tools.retriever import create_retriever_tool
from langchain.agents import create_openai_functions_agent, AgentExecutor
from typing import TypedDict, Annotated, Sequence

class AgentState(TypedDict):
    messages: Annotated[Sequence, HumanMessage | ToolMessage]

class AgenticRAG:
    def __init__(self):
        self.vectorstore = None
        self.retriever = None
        self.tool = None
        self.tools = None
        self.llm = None
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="あなたはLangChainとLangGraphの専門家です。"),
            HumanMessage(content="{input}")
        ])
        self.agent = None
        self.agent_executor = None
        self.workflow = None
        self.search_history = []
        self.memory = {}
        
        # 制御用プロンプト（検索戦略の決定）
        self.control_prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""あなたは検索戦略を決定する制御エージェントです。
以下の点を考慮して、次のアクションを決定してください：

1. これまでの検索結果は質問に答えるのに十分か
2. 異なる検索手法や別の情報源が必要か
3. 追加の検証や情報の補完が必要か

検索履歴：
{search_history}

現在の情報状態：
{current_info}"""),
            HumanMessage(content="{query}")
        ])
        
        # 検索実行用プロンプト
        self.search_prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""情報検索エージェントとして、以下の点を考慮して検索を行ってください：
1. 検索キーワードの適切な選択
2. 検索範囲の決定
3. 結果の関連性の評価"""),
            HumanMessage(content="{query}"),
            SystemMessage(content="これまでの検索履歴:\n{history}")
        ])
        
        # 検証用プロンプト
        self.verification_prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""収集された情報を検証し、以下を評価してください：
1. 情報の信頼性
2. 情報の完全性
3. 情報の一貫性
4. 追加情報の必要性"""),
            HumanMessage(content="質問: {query}\n\n収集された情報:\n{collected_info}")
        ])


    def evaluate_search_strategy(self, query: str, current_info: str) -> dict:
        """検索戦略の評価と決定"""
        control_response = self.llm.invoke(
            self.control_prompt.format_messages(
                query=query,
                search_history="\n".join(self.search_history),
                current_info=current_info
            )
        )
        
        # 制御エージェントの判断を構造化
        try:
            evaluation = {
                "sufficient": "十分" in control_response.content,
                "need_different_source": "別の情報源" in control_response.content,
                "need_verification": "検証" in control_response.content,
                "next_action": "search" if "追加の検索" in control_response.content else "verify"
            }
        except Exception:
            evaluation = {
                "sufficient": False,
                "need_different_source": True,
                "need_verification": True,
                "next_action": "search"
            }
        return evaluation

    def perform_search(self, query: str) -> str:
        """検索の実行"""
        # 検索プロンプトの生成と実行
        search_response = self.llm.invoke(
            self.search_prompt.format_messages(
                query=query,
                history="\n".join(self.search_history)
            )
        )
        
        # 検索の実行
        search_result = self.retriever.invoke(search_response.content)
        
        # 検索履歴の更新
        self.search_history.append(f"検索: {search_response.content}")
        return "\n".join([doc.page_content for doc in search_result])

    def verify_information(self, query: str, collected_info: str) -> dict:
        """情報の検証"""
        verify_response = self.llm.invoke(
            self.verification_prompt.format_messages(
                query=query,
                collected_info=collected_info
            )
        )
        
        # 検証結果の構造化
        try:
            verification = {
                "reliable": "信頼性が高い" in verify_response.content,
                "complete": "完全" in verify_response.content,
                "consistent": "一貫性がある" in verify_response.content,
                "needs_more": "追加情報が必要" in verify_response.content
            }
        except Exception:
            verification = {
                "reliable": False,
                "complete": False,
                "consistent": False,
                "needs_more": True
            }
        return verification

    def initialize(self, model_name="gpt-5"):
        """システムの初期化"""
        if self.vectorstore is None:
            # ドキュメントのロードとベクトル化
            from langchain_community.document_loaders import TextLoader
            loader = TextLoader("docs/langchain_overview.md", encoding='utf-8')
            docs = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100,
                separators=["\n# ", "\n## ", "\n### ", "\n\n", "\n", " ", ""]
            )
            splits = text_splitter.split_documents(docs)

            self.vectorstore = Chroma.from_documents(
                documents=splits,
                embedding=OpenAIEmbeddings()
            )
            self.retriever = self.vectorstore.as_retriever()
            
            # LLMのセットアップ
            self.llm = ChatOpenAI(model=model_name, temperature=0)
            
            # 検索履歴の初期化
            self.search_history = []
            self.memory = {}

    def answer_question(self, question: str) -> str:
        """質問応答の実行"""
        # 初期化確認
        if self.vectorstore is None:
            self.initialize()
        
        # メモリと履歴のリセット
        self.search_history = []
        self.memory = {"collected_info": ""}
        
        max_iterations = 5
        iteration = 0
        
        while iteration < max_iterations:
            # 現在の情報状態の評価
            evaluation = self.evaluate_search_strategy(
                question,
                self.memory.get("collected_info", "")
            )
            
            # 十分な情報が得られた場合
            if evaluation["sufficient"] and not evaluation["need_verification"]:
                break
                
            # 検索の実行
            if evaluation["next_action"] == "search":
                search_result = self.perform_search(question)
                if self.memory.get("collected_info"):
                    self.memory["collected_info"] += "\n\n" + search_result
                else:
                    self.memory["collected_info"] = search_result
                    
            # 情報の検証
            verification = self.verify_information(
                question,
                self.memory.get("collected_info", "")
            )
            
            # 検証結果の記録
            self.memory["verification"] = verification
            
            # 次のイテレーションへ
            iteration += 1
            
            # 情報が十分で信頼性が高い場合は終了
            if verification.get("reliable") and verification.get("complete"):
                break
        
        # 最終的な回答の生成
        final_prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""以下の情報に基づいて、論理的で包括的な回答を生成してください。
収集された情報の信頼性と完全性を考慮し、必要に応じて回答の限界や不確実性についても言及してください。"""),
            HumanMessage(content=f"質問: {question}"),
            SystemMessage(content=f"収集された情報:\n{self.memory.get('collected_info', '')}"),
            SystemMessage(content=f"検証結果:\n{self.memory.get('verification', {})}")
        ])
        
        response = self.llm.invoke(final_prompt.format_messages())
        return response.content

# シングルトンインスタンスの作成
agentic_rag = AgenticRAG()

def run_agentic_rag(question: str, model_name="gpt-5", callback=None) -> str:
    """
    AgenticRAGを実行し、オプションでプロセスの進行状況をコールバックで通知
    
    Args:
        question: ユーザーからの質問
        model_name: 使用するLLMのモデル名
        callback: プロセス更新時に呼び出される関数（オプション）
    """
    # プロセス情報をリセット
    agentic_rag.search_history = []
    agentic_rag.memory = {}
    
    # 初期化
    if callback:
        callback("1. システムを初期化中...")
    agentic_rag.initialize(model_name)
    
    if callback:
        callback("2. 質問を分析中...")
    
    try:
        # 質問の処理開始
        answer = agentic_rag.answer_question(question)
        
        # プロセス情報の収集
        thought_process = []
        
        # 検索履歴の追加
        if agentic_rag.search_history:
            thought_process.append("【検索プロセス】")
            for i, search in enumerate(agentic_rag.search_history, 1):
                thought_process.append(f"{i}. {search}")
        
        # 検証結果の追加
        if 'verification' in agentic_rag.memory:
            thought_process.append("\n【検証結果】")
            verification = agentic_rag.memory['verification']
            if isinstance(verification, dict):
                for key, value in verification.items():
                    thought_process.append(f"- {key}: {value}")
            else:
                thought_process.append(str(verification))
        
        # 最終的な処理結果の通知
        if callback:
            callback(str("\n".join([str(x) for x in thought_process])))
        
        return answer
        
    except Exception as e:
        error_msg = f"エラーが発生しました: {str(e)}"
        if callback:
            callback(f"エラー: {error_msg}")
        return error_msg

if __name__ == "__main__":
    def streaming_callback(message):
        print(message, flush=True)

    print("質問を入力してください（例: LangGraphとは何ですか？）")
    user_input = input("> ")
    result = run_agentic_rag(user_input, callback=streaming_callback)
    print("\n=== AgenticRAGの回答 ===")
    print(result)
    print("\n=== 検索履歴 ===")
    print("\n".join(agentic_rag.search_history))
