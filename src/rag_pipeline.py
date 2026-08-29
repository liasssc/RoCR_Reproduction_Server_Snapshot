import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM


# =========================
# Embedding
# =========================

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# Vector DB
# =========================

db = FAISS.load_local(
    "vectorstore",
    embedding,
    allow_dangerous_deserialization=True
)

# =========================
# LLM
# =========================

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct"
)

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    device_map="mps"
)


def rag_answer(question):

    docs = db.similarity_search(
        question,
        k=2
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
Use the following context to answer.

Context:
{context}

Question:
{question}

Answer:
"""

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to("mps")

    outputs = model.generate(
        **inputs,
        max_new_tokens=128
    )

    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return response


if __name__ == "__main__":

    # question = "What is RAG?"
    question = "What is the capital of France?"
    # 批量测试
    # questions = [
    #
    #     "What is RAG?",
    #
    #     "What is FAISS?",
    #
    #     "What is the capital of France?",
    #
    #     "What is the capital of Japan?"
    #
    # ]

    answer = rag_answer(question)

    print(answer)