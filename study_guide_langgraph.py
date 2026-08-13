"""
Module 2 Phase 1 Mini-Project — LangGraph.

Build the same three-task Study Guide Agent in LangGraph and CrewAI.

Run it with your own topic:
    python study_guide_langgraph.py "temperature in language models"
"""

from __future__ import annotations

import os
import sys
from typing import TypedDict

from dotenv import find_dotenv, load_dotenv
from langgraph.graph import END, StateGraph
from langchain_openai import ChatOpenAI


# Find the .env file
load_dotenv()
load_dotenv(find_dotenv(usecwd=True))

api_key = os.environ.get("OPENROUTER_API_KEY")

if not api_key:
    raise RuntimeError(
        "OPENROUTER_API_KEY not found.\n"
        "Create a file named .env in your project folder containing:\n"
        "    OPENROUTER_API_KEY=sk-or-...\n"
        "then run this script again."
    )


# 1. Configure the OpenRouter model
llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    temperature=0,
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)


# Shared state
class StudyGuideState(TypedDict):
    topic: str
    explanation: str
    example: str
    quiz: str


# Task 1
def explain_topic(state: StudyGuideState) -> StudyGuideState:
    """Task 1: explain the topic in plain language."""

    response = llm.invoke(
        f"Explain {state['topic']} in 2-3 plain-language sentences for a beginner. "
        "Use the commonly accepted technical meaning of the topic. "
        "If the topic has a specific established definition, use that definition "
        "rather than inventing a generic interpretation. "
        "Do not invent facts or statistics. "
        "Do not create an example or quiz yet."
    )

    return {**state, "explanation": response.content}


# Task 2
def create_example(state: StudyGuideState) -> StudyGuideState:
    """Task 2: use the explanation to create an example and misconception."""

    response = llm.invoke(
        f"Topic: {state['topic']}\n\n"
        f"Explanation:\n{state['explanation']}\n\n"
        "Using the topic and explanation above, create one practical example "
        "and one common misconception. Clearly distinguish the practical "
        "example from the misconception."
    )

    return {**state, "example": response.content}


# Task 3
def create_quiz(state: StudyGuideState) -> StudyGuideState:
    """Task 3: use earlier state to create three questions and answers."""

    response = llm.invoke(
        f"Topic: {state['topic']}\n\n"
        f"Explanation:\n{state['explanation']}\n\n"
        f"Example and misconception:\n{state['example']}\n\n"
        "Create exactly three quiz questions based on the material above, "
        "followed by a matching answer key."
    )

    return {**state, "quiz": response.content}


# Build the graph
def build_graph():
    graph = StateGraph(StudyGuideState)

    graph.add_node("explain_topic", explain_topic)
    graph.add_node("create_example", create_example)
    graph.add_node("create_quiz", create_quiz)

    graph.set_entry_point("explain_topic")

    graph.add_edge("explain_topic", "create_example")
    graph.add_edge("create_example", "create_quiz")
    graph.add_edge("create_quiz", END)

    return graph.compile()


# Run the graph
def run_study_guide(topic: str) -> StudyGuideState:
    app = build_graph()

    initial_state: StudyGuideState = {
        "topic": topic,
        "explanation": "",
        "example": "",
        "quiz": "",
    }

    return app.invoke(initial_state)


# Main program
if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]).strip() or "Model Context Protocol"

    result = run_study_guide(topic)

    print(f"# Study Guide: {result['topic']}\n")
    print("## Explanation\n", result["explanation"])
    print("\n## Example and misconception\n", result["example"])
    print("\n## Quiz\n", result["quiz"])
    