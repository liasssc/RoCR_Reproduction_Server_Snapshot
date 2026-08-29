import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 读取文本
with open("data/test.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 文本切块
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=20
)

chunks = splitter.split_text(text)

print(f"生成 Chunk 数量: {len(chunks)}")

# 转Document
docs = []

# 打印文本块编号
for i, chunk in enumerate(chunks):
    docs.append(
        Document(
            page_content=chunk,
            metadata={"chunk_id": i}
        )
    )

# 加载Embedding模型
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# LangChain包装
class LocalEmbedding:
    def embed_documents(self, texts):
        return model.encode(texts).tolist()

    def embed_query(self, text):
        return model.encode(text).tolist()

embedding = LocalEmbedding()

# 建立FAISS索引
vectorstore = FAISS.from_documents(
    docs,
    embedding
)

# 保存
vectorstore.save_local("vectorstore")

print("Index built successfully.")