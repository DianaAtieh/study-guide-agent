import os
from typing import TypedDict
from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, START, END


# 1. Load environment variables

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY is missing")


# 2. Model configuration

MODEL = "openai/gpt-4o-mini"
BASE_URL = "https://openrouter.ai/api/v1"

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)


# 3. Define the LangGraph state

class StudyGuideState(TypedDict):
    topic: str
    explanation: str
    example: str
    quiz: str


# 4. Helper function for calling the model

def call_model(messages):
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
    )

    return response.choices[0].message.content


# 5. Node 1: Explain the topic

def explain_topic(state: StudyGuideState):
    topic = state["topic"]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a patient study guide teacher. "
                "Create accurate and understandable learning material. "
                "Do not invent facts or statistics."
            ),
        },
        {
            "role": "user",
            "content": (
               f"Explain the topic '{topic}' in 2-3 plain-language sentences. "
                "Use the commonly accepted technical meaning of the topic. "
                "If the topic has a specific established definition, use that definition "
                "rather than inventing a generic interpretation. "
                "Do not create an example or quiz yet."
            ),
        },
    ]

    explanation = call_model(messages)

    return {
        "explanation": explanation
    }


# 6. Node 2: Create example and misconception

def create_example(state: StudyGuideState):
    topic = state["topic"]
    explanation = state["explanation"]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a patient study guide teacher. "
                "Create accurate and understandable learning material. "
                "Do not invent facts."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Topic: {topic}\n\n"
                f"Explanation:\n{explanation}\n\n"
                "Based on the topic and explanation above, provide:\n"
                "1. One practical example.\n"
                "2. One common misconception.\n"
                "Clearly label and distinguish the practical example "
                "from the misconception."
            ),
        },
    ]

    example = call_model(messages)

    return {
        "example": example
    }


# 7. Node 3: Create the quiz

def create_quiz(state: StudyGuideState):
    topic = state["topic"]
    explanation = state["explanation"]
    example = state["example"]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a patient study guide teacher. "
                "Create accurate and understandable learning material. "
                "Do not invent facts."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Topic: {topic}\n\n"
                f"Explanation:\n{explanation}\n\n"
                f"Example and misconception:\n{example}\n\n"
                "Create exactly three quiz questions based on the material above. "
                "After the three questions, provide an answer key with the answer "
                "to each question. "
                "Do not create more than three questions."
            ),
        },
    ]

    quiz = call_model(messages)

    return {
        "quiz": quiz
    }


# 8. Build the LangGraph graph

builder = StateGraph(StudyGuideState)

builder.add_node("explain_topic", explain_topic)
builder.add_node("create_example", create_example)
builder.add_node("create_quiz", create_quiz)


# 9. Add explicit edges

builder.add_edge(START, "explain_topic")
builder.add_edge("explain_topic", "create_example")
builder.add_edge("create_example", "create_quiz")
builder.add_edge("create_quiz", END)


# 10. Compile the graph

graph = builder.compile()


# 11. Run the Study Guide Agent

topic = "temperature in language models"

result = graph.invoke(
    {
        "topic": topic,
        "explanation": "",
        "example": "",
        "quiz": "",
    }
)


# 12. Print the complete study guide

print("\n## Explanation")
print(result["explanation"])

print("\n## Example and misconception")
print(result["example"])

print("\n## Quiz")
print(result["quiz"])

