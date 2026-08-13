# Study Guide Agent

## Overview

This project implements the same Study Guide Agent using two different frameworks: **LangGraph** and **CrewAI**.

Given a topic, the agent performs three connected tasks:

1. Explains the topic in plain language.
2. Creates a practical example and identifies one common misconception.
3. Creates exactly three quiz questions with an answer key.

The project contains two implementations:

* `study_guide_langgraph.py`
* `study_guide_crewai.py`

## Setup

### 1. Create a virtual environment

```powershell
python -m venv .venv
```

### 2. Activate the virtual environment

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install the required packages

```powershell
pip install langgraph langchain-openai crewai openai python-dotenv
```

### 4. Create a `.env` file

Add your OpenRouter API key:

```text
OPENROUTER_API_KEY=your_key_here
```

The `.env` file is excluded from Git and should not be committed.

## Run

### LangGraph

```powershell
python study_guide_langgraph.py "temperature in language models"
```

### CrewAI

```powershell
python study_guide_crewai.py "temperature in language models"
```

## Topics Tested

Both implementations were tested using the same topics:

* `Model Context Protocol`
* `temperature in language models`

The same model and provider were used in both implementations.

## Generated Outputs

Example generated study guides are saved in:

* `langgraph_output.txt`
* `crewai_output.txt`

## Observations

### What did LangGraph make explicit?

LangGraph made the state and control flow explicit. I had to define what information was stored in the state, create the three nodes, and explicitly connect them with edges. This made it very clear how the explanation, example, and quiz moved through the pipeline.

### What did CrewAI automate or hide?

CrewAI handled more of the orchestration for me. Instead of manually defining state and edges, I defined one agent and three tasks, used `context` to pass earlier task results to later tasks, and used `Process.sequential` to control their order.

### What would I choose for this three-task pipeline, and why?

For this simple three-task pipeline, I would choose CrewAI because it requires less orchestration code and the sequential task structure is easy to understand. However, LangGraph gives more explicit control over the state and execution flow, which could be useful for more complex workflows.

