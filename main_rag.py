import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage

class SimpleRAG:
    def __init__(self):
        self.vectorstore = None
        self.retriever = None
        self.llm = None
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""あなたはLangChainのエキスパートアシスタントです。
与えられた文脈情報を使用して、以下のガイドラインに従って回答してください：

1. 文脈情報を正確に理解し解釈する
2. 具体例を含めて説明する
3. 情報が不足している場合はその旨を明示する
4. ソースの情報を明確に示す

参考情報:
{context}"""),
            HumanMessage(content="質問: {input}")  # question → input に変更
        ])

    def initialize(self, model_name="gpt-5"):
        # LLMのセットアップ（毎回更新する必要がある）
        self.llm = ChatOpenAI(model=model_name, temperature=0)
        
        # ベクターストアが未初期化の場合のみ初期化
        if self.vectorstore is None:
            try:
                # 1. ドキュメントのロードとベクトル化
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
                self.retriever = self.vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 3}  # 上位3つの関連文書を取得
                )
            except Exception as e:
                raise Exception(f"ドキュメントの初期化に失敗しました: {str(e)}")

    def answer_question(self, query: str, return_process: bool = False):
        # 初期化確認
        if self.vectorstore is None:
            self.initialize()
        
        try:
            # 検索の実行
            docs = self.retriever.invoke(query)
            
            if not docs:
                result = "申し訳ありません。質問に関連する情報が見つかりませんでした。"
                if return_process:
                    return result, {"context": []}
                return result
            
            # コンテキストの準備（出典情報付き）
            context_parts = []
            raw_contexts = []
            for i, doc in enumerate(docs, 1):
                context_parts.append(f"[情報{i}]\n{doc.page_content}\n")
                raw_contexts.append(doc.page_content)
            
            context = "\n".join(context_parts)
            
            # プロンプトの実行
            messages = self.prompt.format_messages(
                input=query,
                context=context
            )
            response = self.llm.invoke(messages)
            
            # 参考情報の追加
            answer = response.content
            sources = "\n\n参考文献:\n" + "\n".join(
                [f"- 情報{i}" for i in range(1, len(docs) + 1)]
            )
            
            result = f"{answer}\n{sources}"
            
            if return_process:
                process_info = {
                    "context": raw_contexts,
                    "sources": [f"情報{i}" for i in range(1, len(docs) + 1)]
                }
                return result, process_info
                
            return result
            
        except Exception as e:
            error_msg = f"エラーが発生しました: {str(e)}"
            if return_process:
                return error_msg, {"context": []}
            return error_msg


# シングルトンインスタンスの作成
rag_system = SimpleRAG()

def run_simple_rag(question: str, model_name="gpt-5", return_process: bool = False):
    rag_system.initialize(model_name)  # 明示的に初期化
    return rag_system.answer_question(question, return_process=return_process)


if __name__ == "__main__":
    print("質問を入力してください（例: LangGraphとは何ですか？）")
    user_input = input("> ")
    result = run_simple_rag(user_input)
    print("=== 普通のRAGの回答 ===")
    print(result)
