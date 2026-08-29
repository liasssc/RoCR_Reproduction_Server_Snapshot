import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

# 加载Embedding模型
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 加载向量库
db = FAISS.load_local(
    "vectorstore",
    embedding,
    allow_dangerous_deserialization=True
)

# 查询
query = "What is the capital of Japan?"
# query = "What is RAG?"

results = db.similarity_search_with_score(
    query,
    k=5
)

# score 欧氏距离
for doc, score in results:
    print("="*50)
    print("Chunk:", doc.metadata["chunk_id"])
    print("Score:", score)
    print(doc.page_content)
