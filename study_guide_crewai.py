"""
Module 2 Phase 1 Mini-Project — CrewAI.

Build one Agent with three sequential Tasks.

Run it with your own topic:
    python study_guide_crewai.py "temperature in language models"
"""

from __future__ import annotations

import os
import sys

from dotenv import find_dotenv, load_dotenv
from crewai import Agent, Crew, LLM, Process, Task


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


# 1. Configure the same OpenRouter model
llm = LLM(
    model="openrouter/openai/gpt-4o-mini",
    temperature=0,
    api_key=api_key,
)


def build_crew() -> Crew:

    # 2. Create ONE study-guide Agent
    teacher = Agent(
        role="Patient Study Guide Teacher",
        goal=(
            "Create accurate, clear, and understandable study material "
            "for learners."
        ),
        backstory=(
            "You are a patient teacher who explains difficult topics simply. "
            "You must not invent facts, statistics, or unsupported claims."
        ),
        llm=llm,
        verbose=True,
    )


    # 3. Explanation task
    explain_task = Task(
        description=(
            "Explain the topic '{topic}' in 2-3 plain-language sentences. "
            "Use the commonly accepted technical meaning of the topic. "
            "If the topic has a specific established definition, use that "
            "definition rather than inventing a generic interpretation. "
            "Do not invent statistics or facts. "
            "Do not create an example or quiz yet."
        ),
        expected_output=(
            "A concise 2-3 sentence plain-language explanation."
        ),
        agent=teacher,
    )


    # 4. Example task
    example_task = Task(
        description=(
            "Using the explanation from the previous task, create one "
            "practical example and one common misconception for '{topic}'. "
            "Clearly distinguish the example from the misconception."
        ),
        expected_output=(
            "One clearly labeled practical example and one clearly labeled "
            "common misconception."
        ),
        agent=teacher,
        context=[explain_task],
    )


    # 5. Final study-guide task
    quiz_task = Task(
        description=(
            "Assemble the complete study guide for '{topic}'. Include the "
            "explanation, the practical example and misconception, then exactly "
            "three questions followed by a matching answer key. "
            "Use these exact sections:\n"
            "## Explanation\n"
            "## Example and misconception\n"
            "## Quiz\n"
            "Preserve the earlier work and do not output only the quiz."
        ),
        expected_output=(
            "A complete guide with Explanation, Example and misconception, "
            "and Quiz sections, including exactly three questions and "
            "a matching answer key."
        ),
        agent=teacher,
        context=[explain_task, example_task],
    )


    # 6. One sequential Crew
    return Crew(
        agents=[teacher],
        tasks=[explain_task, example_task, quiz_task],
        process=Process.sequential,
        verbose=True,
        tracing=False,
    )


if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]).strip() or "Model Context Protocol"

    crew = build_crew()

    result = crew.kickoff(
        inputs={"topic": topic}
    )

    print(result)
    