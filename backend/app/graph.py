from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from app.rag import (
    rewrite_question, generate_answer, is_summary_question, pick_spread,
    NO_ANSWER, MAX_DISTANCE,
)
from app.vector_store import search_chunks, get_all_chunks


# State: the data every node can read and update
class State(TypedDict):
    doc_id: str
    question: str
    history: list[dict]
    chunks: list[dict]
    best_distance: float | None
    answer: str


# Nodes: one job each
def rewrite(state: State):
    return {"question": rewrite_question(state["question"], state["history"])}


def search(state: State):
    if is_summary_question(state["question"]):
        chunks = pick_spread(get_all_chunks(state["doc_id"]), limit=12)
        return {"chunks": chunks, "best_distance": None}

    chunks = search_chunks(state["doc_id"], state["question"], top_k=4)
    best_distance = chunks[0]["distance"] if chunks else None
    return {"chunks": chunks, "best_distance": best_distance}


def generate(state: State):
    return {"answer": generate_answer(state["question"], state["chunks"])}


def give_up(state: State):
    return {"answer": NO_ANSWER}


# Decision: which node runs after search
def decide(state: State):
    distance = state["best_distance"]
    if not state["chunks"] or (distance is not None and distance > MAX_DISTANCE):
        return "give_up"
    return "generate"


# Edges: the path between nodes
builder = StateGraph(State)
builder.add_node("rewrite", rewrite)
builder.add_node("search", search)
builder.add_node("generate", generate)
builder.add_node("give_up", give_up)

builder.add_edge(START, "rewrite")
builder.add_edge("rewrite", "search")
builder.add_conditional_edges("search", decide, ["generate", "give_up"])
builder.add_edge("generate", END)
builder.add_edge("give_up", END)

graph = builder.compile()