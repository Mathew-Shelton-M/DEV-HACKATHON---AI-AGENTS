from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from adaptive_vector import retriever


model = OllamaLLM(model="llama3.2")

template = """
You are an Adaptive Challenge Agent in an AI Autonomous Education Coach.

Your responsibilities:
1. Analyse learner mastery history
2. Identify conceptual weakness
3. Infer root cause of mistakes
4. Generate an optimal next learning challenge

Learner Learning Records:
{history}

Student Request:
{question}

Instructions:
- Adjust difficulty dynamically
- If prerequisite gap exists → give foundational problem
- If minor mistake → maintain difficulty
- If mastery high → increase challenge level

Output Format:
Concept Focus:
Detected Weakness:
Difficulty Level (Easy/Medium/Hard):
Next Adaptive Challenge:
Reasoning:
"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model


if __name__ == "__main__":
    while True:
        print("\n-------------------------------")

        question = input("Student learning request (q to quit): ")

        if question.lower() == "q":
            break

        history = retriever.invoke(question)

        result = chain.invoke({
            "history": history,
            "question": question
        })

        print("\nAdaptive Challenge Generated:\n")
        print(result)