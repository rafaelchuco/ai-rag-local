import ollama

# Leer archivo
with open("../data/doc01.txt", "r") as f:
    context = f.read()

while True:
    question = input("Pregunta: ")

    if question.lower() == "salir":
        break

    prompt = f"""
    Eres un asistente que responde preguntas SOLO con la información proporcionada.

    Si la respuesta NO está en el contexto, responde exactamente:
    "No tengo esa información"

    Contexto:
    {context}

    Pregunta: {question}
    """

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\nRespuesta:", response["message"]["content"])