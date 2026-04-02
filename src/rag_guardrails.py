import ollama
import numpy as np
import os

# --- 1. Cargar docs ---
base_dir = os.path.dirname(__file__)
data_path = os.path.join(base_dir, "../data")

documents = []

for filename in os.listdir(data_path):
    if filename.endswith(".txt"):
        with open(os.path.join(data_path, filename), "r", encoding="utf-8") as f:
            documents.append(f.read())

# --- 2. Chunking ---
def chunk_text(text, size=200):
    return [text[i:i + size] for i in range(0, len(text), size)]

chunks = []
for doc in documents:
    chunks.extend(chunk_text(doc))

# --- 3. Embeddings ---
def get_embedding(text):
    return ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )["embedding"]

print("⚡ Generando embeddings...")
embeddings = [get_embedding(chunk) for chunk in chunks]

# --- 4. Similaridad ---
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# --- 5. Guardrail threshold ---
SIMILARITY_THRESHOLD = 0.55  # ajustable

# --- 6. Loop ---
while True:
    question = input("\n🧠 Pregunta: ")

    if question.lower() == "salir":
        break

    question_embedding = get_embedding(question)

    similarities = [
        cosine_similarity(question_embedding, emb)
        for emb in embeddings
    ]

    max_similarity = max(similarities)

    print(f"🔎 Similaridad máxima: {max_similarity:.2f}")

    # --- 🚨 GUARDRAIL ---
    if max_similarity < SIMILARITY_THRESHOLD:
        print("\n🤖 Respuesta: No tengo esa información")
        continue

    # --- TOP-K ---
    top_k = 5
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    context = "\n".join([chunks[i] for i in top_indices])

    # --- Prompt ---
    messages = [
        {
            "role": "system",
            "content": """Responde solo con el contexto.
Si no está claro: "No tengo esa información"
Responde en español.
"""
        },
        {
            "role": "system",
            "content": f"Contexto:\n{context}"
        },
        {
            "role": "user",
            "content": question
        }
    ]

    response = ollama.chat(
        model="llama3",
        messages=messages,
        options={"temperature": 0.2}
    )

    print("\n🤖 Respuesta:", response["message"]["content"])