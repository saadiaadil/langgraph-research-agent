"""
Research -> Fact-Check -> Publish multi-agent system built with LangGraph.

THE IDEA
--------
Three "agents" (really: LLM calls with different prompts/roles) collaborate
through a shared state object:

    1. Researcher  - searches the web and compiles findings on a topic
    2. Critic       - reviews the research and decides APPROVE or REVISE
    3. Writer       - only runs once the Critic approves; writes the final article

The interesting LangGraph concept here is the CONDITIONAL EDGE:
after the Critic runs, we branch based on its verdict:
    - "REVISE" -> loop back to the Researcher (with feedback)
    - "APPROVE" -> move on to the Writer

We cap the loop at MAX_ITERATIONS so a stubborn Critic can't loop forever.

RUN IT
------
1. pip install -r requirements.txt
2. cp .env.example .env   (then paste your OpenAI key into .env)
3. python research_agent.py
"""

import os
from typing import TypedDict, List

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, END

load_dotenv()

# ---------------------------------------------------------------------------
# 1. STATE
# ---------------------------------------------------------------------------
# This is the "shared memory" that flows through every node in the graph.
# Every node reads from it and returns a dict of updates to merge into it.

class ResearchState(TypedDict):
    topic: str
    research_notes: str
    critique_feedback: str
    verdict: str          # "APPROVE" or "REVISE"
    iteration: int
    final_article: str
    history: List[str]    # simple log so you can see what happened at each step


MAX_ITERATIONS = 3

# ---------------------------------------------------------------------------
# 2. TOOLS + LLM
# ---------------------------------------------------------------------------
# DuckDuckGoSearchRun needs no API key -- good for a first project.
# Using Groq here -- it's free, fast, and has a stable API key format.
# Swap for a fully local, free model via Ollama if you'd rather not use any API key:
#   from langchain_community.chat_models import ChatOllama
#   llm = ChatOllama(model="llama3")

search_tool = DuckDuckGoSearchRun()
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.3)


# ---------------------------------------------------------------------------
# 3. NODES
# ---------------------------------------------------------------------------
# Each node is just a Python function: (state) -> partial state update

def researcher_node(state: ResearchState) -> dict:
    print(f"\n🔎 [Researcher] Researching: {state['topic']} (iteration {state['iteration'] + 1})")

    # If the critic left feedback from a previous round, feed it back in
    feedback_note = ""
    if state.get("critique_feedback"):
        feedback_note = (
            f"\n\nA previous reviewer gave this feedback -- address it this time:\n"
            f"{state['critique_feedback']}"
        )

    search_results = search_tool.run(state["topic"])

    prompt = f"""You are a research assistant. Using the web search results below,
write a clear, well-organized set of research notes (bullet points) about the topic.
Include concrete facts, figures, or examples where possible.

Topic: {state['topic']}

Web search results:
{search_results}
{feedback_note}
"""
    notes = llm.invoke(prompt).content

    return {
        "research_notes": notes,
        "iteration": state["iteration"] + 1,
        "history": state["history"] + [f"Researcher produced notes (iteration {state['iteration'] + 1})"],
    }


def critic_node(state: ResearchState) -> dict:
    print("🧐 [Critic] Reviewing research notes...")

    prompt = f"""You are a strict fact-checking editor. Review these research notes
for completeness, clarity, and whether they contain enough substance to write a
short article from.

Research notes:
{state['research_notes']}

Respond in exactly this format:
VERDICT: APPROVE or REVISE
FEEDBACK: <one or two sentences of specific, actionable feedback>
"""
    response = llm.invoke(prompt).content

    # crude parsing -- fine for a learning project
    verdict = "REVISE"
    feedback = response
    for line in response.splitlines():
        if line.upper().startswith("VERDICT:"):
            verdict = "APPROVE" if "APPROVE" in line.upper() else "REVISE"
        if line.upper().startswith("FEEDBACK:"):
            feedback = line.split(":", 1)[1].strip()

    print(f"   -> Verdict: {verdict}")

    return {
        "verdict": verdict,
        "critique_feedback": feedback,
        "history": state["history"] + [f"Critic verdict: {verdict} ({feedback})"],
    }


def writer_node(state: ResearchState) -> dict:
    print("✍️  [Writer] Writing final article...")

    prompt = f"""You are a writer. Using the approved research notes below, write a
short, engaging article (3-4 paragraphs) on the topic for a general audience.

Topic: {state['topic']}

Research notes:
{state['research_notes']}
"""
    article = llm.invoke(prompt).content

    return {
        "final_article": article,
        "history": state["history"] + ["Writer produced final article"],
    }


# ---------------------------------------------------------------------------
# 4. CONDITIONAL EDGE LOGIC
# ---------------------------------------------------------------------------
# This function looks at the state AFTER critic_node runs and decides which
# node to go to next. This is the core "agentic decision" of the whole graph.

def route_after_critic(state: ResearchState) -> str:
    if state["verdict"] == "APPROVE":
        return "writer"
    if state["iteration"] >= MAX_ITERATIONS:
        print("   ⚠️  Max iterations reached -- forcing approval to avoid infinite loop.")
        return "writer"
    return "researcher"


# ---------------------------------------------------------------------------
# 5. BUILD THE GRAPH
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("researcher", researcher_node)
    graph.add_node("critic", critic_node)
    graph.add_node("writer", writer_node)

    graph.set_entry_point("researcher")
    graph.add_edge("researcher", "critic")

    # This is the conditional branch: critic -> (researcher | writer)
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "researcher": "researcher",
            "writer": "writer",
        },
    )

    graph.add_edge("writer", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# 6. RUN IT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("CHECKPOINT 1: script started")

    if not os.getenv("GROQ_API_KEY"):
        print("CHECKPOINT 2: GROQ_API_KEY missing, exiting")
        raise SystemExit("Missing GROQ_API_KEY. Check your .env file.")

    print("CHECKPOINT 3: API key found")

    app = build_graph()

    print("CHECKPOINT 4: graph built, about to ask for topic")

    topic = input("What topic should the agents research and write about? ").strip()

    print(f"CHECKPOINT 5: got topic = '{topic}'")

    if not topic:
        topic = "The impact of AI agents on software development"

    initial_state: ResearchState = {
        "topic": topic,
        "research_notes": "",
        "critique_feedback": "",
        "verdict": "",
        "iteration": 0,
        "final_article": "",
        "history": [],
    }

    result = app.invoke(initial_state)

    print("\n" + "=" * 60)
    print("STEP-BY-STEP LOG")
    print("=" * 60)
    for step in result["history"]:
        print(f"- {step}")

    print("\n" + "=" * 60)
    print("FINAL ARTICLE")
    print("=" * 60)
    print(result["final_article"])
