import os
from simple_llm import run_simple_llm

def test_run_simple_llm():
    """SimpleLLMの基本的な機能テスト"""
    
    # APIキーの確認
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("警告: OpenAI APIキーが設定されていません")
        return
    
    # テストケース
    test_questions = [
        "こんにちは",
        "LangChainについて説明してください",
        "2+2は？"
    ]
    
    print("\n=== 自動テスト開始 ===")
    for question in test_questions:
        print(f"\n質問: {question}")
        # 回答を取得
        response = run_simple_llm(question, "gpt-3.5-turbo")
        print(f"回答: {response}")
        
        # テスト条件
        if not isinstance(response, str):
            raise AssertionError("応答が文字列ではありません")
        if len(response.strip()) == 0:
            raise AssertionError("応答が空です")
        if "{question}" in response:
            raise AssertionError("プレースホルダーが残っています")
        if "エラーが発生しました" in response:
            raise AssertionError("エラーが発生しています")
        print("✓ テスト通過")
    print("\n=== 自動テスト完了 ===\n")

if __name__ == "__main__":
    test_run_simple_llm()