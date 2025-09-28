# AgenticRAG Demo

LangGraph公式チュートリアル「AgenticRAG」  
https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_agentic_rag/  
の内容をそのまま動かすためのPythonプログラム一式です。

## セットアップ手順

1. Python 3.9以上をインストール
2. 必要なパッケージをインストール
   ```
   pip install -r requirements.txt
   ```
3. OpenAI APIキーを環境変数`OPENAI_API_KEY`に設定

## サンプル実行方法と比較

### 普通のRAG
```
python main_rag.py
```
質問例:  
```
LangGraphとは何ですか？
```
→ 検索＋LLMのみのシンプルなRAGの挙動を確認できます。

### AgenticRAG (LangGraph)
```
python main.py
```
同じ質問例で実行してください。  
→ ツール呼び出しを繰り返すAgenticRAGの挙動を確認できます。

**両者の出力を比較することで、AgenticRAGの特徴や違いを体感できます。**

## 注意
- OpenAI APIキーが必要です。
- チュートリアルのコードをそのまま使用しています。

## Todo
品質向上に向け、以下の修正対応が必要
最優先（本番動作に直結）

Retriever入力の短文化（検索精度の劇的改善）

対象: main.py: AgenticRAG.perform_search, main_rag.py(SimpleRAG).answer_question

変更: LLMに「最終検索クエリだけをJSONで返す」よう構造化出力を強制し、そのfinal_queryのみをretriever.invoke()へ渡す。

受入基準: 長文質問でもretrieverに渡る文字列長が~20〜100字程度に収まり、再現性が高い。

構造化出力で制御判断を厳密化

対象: AgenticRAG.evaluate_search_strategy, verify_information

変更: 「十分/検証が必要/別ソース」等の日本語フリーテキストの包含判定を廃止。pydanticやwith_structured_outputで {"sufficient": bool, "need_verification": bool, "next_action": "search|verify|answer"} を必須に。

受入基準: 10回実行しても分岐がブレず、ログにJSONが残る。

出典（citations）の明示

対象: SimpleRAG.answer_question, AgenticRAG.answer_question

変更: 使ったDocumentごとに doc.metadata["source"]（ファイル名/URL/パス）を回答末尾に列挙。「情報1」等の抽象名は廃止。

受入基準: 回答末尾に人が確認可能な出典が並ぶ（最低1件以上）。

Chromaの永続化と既存インデックス再利用

対象: initialize()（両RAG）

変更: persist_directory="vector_store" を設定。存在判定（chroma-collections.parquet 等の有無）で再利用 or 初期構築を分岐。

受入基準: 2回目以降の起動で再インデックスが走らず、検索が高速化。

ドキュメント未存在時のフォールバック

対象: initialize()（両RAG）

変更: docs/langchain_overview.md が無ければ丁寧に“情報不足”を返す（例外で落とさない）。必要なら WebBaseLoader をオプション化。

受入基準: 文書が無くてもアプリは落ちず、ユーザーに次アクション（文書追加）が伝わる。

APIキーの扱い（Streamlit側）

対象: app.py

変更: .env/st.secrets優先で読み、st.sidebar.text_inputが空ならそのまま。毎回 os.environ[...] を上書きしない（現在の実装はOKだが、セッション切替で意図せず残る場合があるため、終了時クリアか st.session_stateに持つ）。

受入基準: APIキー未設定でもUIは落ちず、設定後に即動作。

高優先（品質・再現性の底上げ）

Retrieverパラメータの最適化 & 一貫化

対象: 両RAGのas_retriever

変更: search_type="mmr", k=4, fetch_k=16, lambda_mult=0.7 を統一。

受入基準: 既知の質問セットでRecall/Precisionが改善（主観でOK）。

テキスト分割の統一とメタデータ付与

対象: RecursiveCharacterTextSplitter

変更: chunk_size=500, chunk_overlap=50 に統一。TextLoader/他ローダーで**metadata={"source": path or url}** を必ず持たせる。

受入基準: 取り違いがなく、出典が常に表示される。

例外分類とユーザー向けメッセージ

対象: initialize(), answer_question()

変更: 例外をカテゴリ分け（ファイル未検出/ベクトルストア不整合/APIキー不備/ネットワーク/埋め込み失敗）し、短く要点だけUIに表示。

受入基準: どこで何が起きたかが1行で把握できる。

未使用コード・インポートの削除 / 型の是正

対象: AgentState, 使っていない WebBaseLoader, create_retriever_tool, create_openai_functions_agent, AgentExecutor, StateGraph, END など

変更: 不要なら削除。AgentState.messages は Sequence[BaseMessage] に修正。

受入基準: ruff/flake8 が警告ゼロ、タイプチェック通過。

LLM/Embeddingモデル名の明示

対象: 両RAGの OpenAIEmbeddings(), ChatOpenAI(model=...)

変更: Embedding を text-embedding-3-large 等に固定。LLMはUI選択をそのまま使うが、既定値の変更に備え明記。

受入基準: 環境差での挙動ブレが減少。

最終プロンプトの整形（ノイズ混入防止）

対象: AgenticRAG.answer_question の最終出力

変更: PythonのdictをそのままSystemMessageに埋め込まない。要約したテキストに整形の上で渡す。

受入基準: 回答文が常に自然文で、機械的な辞書表示が無い。

中優先（UX/コスト最適化）

検証フェーズのバッチ化

対象: AgenticRAG.answer_question

変更: 毎反復で検証しない。N回検索したら1回検証（例: 検索2回ごとに検証）。

受入基準: 1問あたりのAPIコールが約30〜50%減。

進捗ログの整形（Streamlit）

対象: update_process()

変更: マークダウン三連バッククォートでの追記表示の崩れ防止。st.code(text, language="text")に統一。

受入基準: 行が増えても視認性が保たれる。

“参照したコンテキスト”表示の改善

対象: 「通常のRAG」のプロセス表示

変更: doc.metadata["source"] と最初の数行だけを折り畳みで出す（st.expander）。

受入基準: 画面が冗長にならず、必要時に展開できる。

QA評価の最小セットを同梱（回帰テスト）

対象: リポジトリ直下 eval/

変更: 5〜10問の固定質問＋期待出力のポイント（キーワード）を用意し、pytest -k evalで簡易スコアを出す。

受入基準: リファクタ後も最低スコアが維持される。

低優先（クリーンアップ/拡張余地）

LangGraphの実活用 or いったん撤去

対象: langgraph 周辺

変更: 実際に plan -> retrieve -> verify -> decide -> answer のノードDAGを組むか、現状未使用なら依存を外す。

受入基準: 依存関係が目的に合致。

文書追加API（アップサート）

対象: 両RAGに upsert_documents(files: List[str])

変更: 追加ファイルを分割→vectorstore.add_documents()→persist()。

受入基準: 追加後に再起動不要で検索反映。

Contextual Compressionの導入（長文対策）

対象: retriever

変更: ContextualCompressionRetriever + LLMChainExtractor を挟み、長文チャンクの要約を使う。

受入基準: 長文ソースでも回答が簡潔に。

ログ/計測

対象: 全体

変更: 1問ごとにAPIコール数/トークン/所要秒をst.sidebarに出す。

受入基準: 最適化の指針が見える。