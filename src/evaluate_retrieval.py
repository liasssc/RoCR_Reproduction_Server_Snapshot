import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# =========================
# Embedding
# =========================

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# Load Vector DB
# =========================

db = FAISS.load_local(
    "vectorstore",
    embedding,
    allow_dangerous_deserialization=True
)

# =========================
# Load Eval Dataset
# =========================

with open("data/eval.json", "r") as f:
    dataset = json.load(f)

# =========================
# Metrics
# =========================

recall_at_1 = 0
recall_at_3 = 0
recall_at_5 = 0

mrr_total = 0

N = len(dataset)

# =========================
# Evaluation Loop
# =========================

for sample in dataset:

    question = sample["question"]
    evidence = sample["evidence"]

    results = db.similarity_search(
        question,
        k=5
    )

    retrieved_texts = [
        doc.page_content
        for doc in results
    ]

    rank = None

    for i, text in enumerate(retrieved_texts):

        if evidence in text:

            rank = i + 1
            break

    # Recall@1
    if rank is not None and rank <= 1:
        recall_at_1 += 1

    # Recall@3
    if rank is not None and rank <= 3:
        recall_at_3 += 1

    # Recall@5
    if rank is not None and rank <= 5:
        recall_at_5 += 1

    # MRR
    if rank is not None:
        mrr_total += 1 / rank

    print("=" * 60)
    print("Question:", question)
    print("Rank:", rank)

# =========================
# Final Results
# =========================

print("\n")
print("=" * 60)
print("Evaluation Results")
print("=" * 60)

print("Recall@1 =", recall_at_1 / N)
print("Recall@3 =", recall_at_3 / N)
print("Recall@5 =", recall_at_5 / N)
print("MRR      =", mrr_total / N)