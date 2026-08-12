import os

from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY is missing")


# --------------------------------------------------
# 2. Configure the model
# --------------------------------------------------

llm = LLM(
    model="openai/gpt-4o-mini",
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1",
)


# --------------------------------------------------
# 3. Create one Study Guide Agent
# --------------------------------------------------

study_guide_agent = Agent(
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


# --------------------------------------------------
# 4. Task 1: Explain the topic
# --------------------------------------------------

explain_task = Task(
    description=(
        "Explain the topic '{topic}' in 2-3 plain-language sentences. "
        "Use the commonly accepted technical meaning of the topic. "
        "If the topic has a specific established definition, use that definition "
        "rather than inventing a generic interpretation. "
        "Do not invent statistics or facts. "
        "Do not create an example or quiz yet."
    ),
    expected_output=(
        "A clear 2-3 sentence plain-language explanation of the topic."
    ),
    agent=study_guide_agent,
)


# --------------------------------------------------
# 5. Task 2: Create example and misconception
# --------------------------------------------------

example_task = Task(
    description=(
        "Using the explanation from the previous task, create:\n"
        "1. One practical example related to '{topic}'.\n"
        "2. One common misconception about the topic.\n"
        "Clearly distinguish the example from the misconception."
    ),
    expected_output=(
        "One clearly labeled practical example and one clearly labeled "
        "common misconception."
    ),
    agent=study_guide_agent,
    context=[explain_task],
)


# --------------------------------------------------
# 6. Task 3: Create quiz and assemble final guide
# --------------------------------------------------

quiz_task = Task(
    description=(
        "Using the explanation and the example/misconception from the earlier tasks, "
        "create exactly three quiz questions about '{topic}', followed by an answer key. "
        "Then assemble the complete final study guide with these exact sections:\n\n"
        "## Explanation\n"
        "## Example and misconception\n"
        "## Quiz\n\n"
        "Include the earlier explanation and example/misconception in the final guide. "
        "Do not produce only the quiz."
    ),
    expected_output=(
        "A complete study guide containing the Explanation section, "
        "Example and misconception section, and a Quiz section with "
        "exactly three questions and an answer key."
    ),
    agent=study_guide_agent,
    context=[explain_task, example_task],
)


# --------------------------------------------------
# 7. Create the Crew
# --------------------------------------------------

crew = Crew(
    agents=[study_guide_agent],
    tasks=[
        explain_task,
        example_task,
        quiz_task,
    ],
    process=Process.sequential,
    tracing=False,
    verbose=True,
)


# --------------------------------------------------
# 8. Run the Crew
# --------------------------------------------------

topic = "temperature in language models"

result = crew.kickoff(
    inputs={
        "topic": topic
    }
)


# --------------------------------------------------
# 9. Print the complete study guide
# --------------------------------------------------

print("\n" + str(result))
