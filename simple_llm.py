from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

class SimpleLLM:
    def __init__(self):
        self.llm = None

    def initialize(self, model_name="gpt-5"):
        """LLMの初期化"""
        self.llm = ChatOpenAI(model=model_name, temperature=0)

    def answer_question(self, question: str) -> str:
        """質問に対する回答を生成"""
        try:
            if self.llm is None:
                self.initialize()

            # メッセージを直接作成
            messages = [
                SystemMessage(content="あなたは親切で丁寧なAIアシスタントです。ユーザーの質問に対して、明確で具体的な回答を提供してください。"),
                HumanMessage(content=question)
            ]
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            return f"エラーが発生しました: {str(e)}"

# シングルトンインスタンスの作成
simple_llm = SimpleLLM()

def run_simple_llm(question: str, model_name="gpt-5") -> str:
    simple_llm.initialize(model_name)
    return simple_llm.answer_question(question)

if __name__ == "__main__":
    print("質問を入力してください：")
    user_input = input("> ")
    result = run_simple_llm(user_input)
    print("\n=== AIの回答 ===")
    print(result)
