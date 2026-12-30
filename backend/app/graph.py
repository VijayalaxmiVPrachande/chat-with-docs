from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from app.llm import llm
from app.rag import (
    rewrite_question, generate_answer, is_summary_question, pick_spread,
    NO_ANSWER, MAX_DISTANCE,
)
from app.vector_store import search_chunks, get_all_chunks


reword_prompt = ChatPromptTemplate.from_messages([
    ("system", """The search found nothing useful. Reword the question using different words,
so it can match text in a document. Do not answer it. Return only the question."""),
    ("human", "{question}"),
])
reword_chain = reword_prompt | llm | StrOutputParser()


class State(TypedDict):
    doc_id: str
    question: str       # what the user is asking
    history: list[dict]
    search_query: str   # what we search with
    retries: int        # how many times we tried again
    chunks: list[dict]
    best_distance: float | None
    answer: str


def rewrite(state: State):
    question = rewrite_question(state["question"], state["history"])
    return {"question": question, "search_query": question, "retries": 0}


def search(state: State):
    if is_summary_question(state["question"]):
        chunks = pick_spread(get_all_chunks(state["doc_id"]), limit=12)
        return {"chunks": chunks, "best_distance": None}

    print("Searched for:", state["search_query"])
    chunks = search_chunks(state["doc_id"], state["search_query"], top_k=4)
    best_distance = chunks[0]["distance"] if chunks else None
    return {"chunks": chunks, "best_distance": best_distance}


def reword(state: State):
    new_query = str(reword_chain.invoke({"question": state["question"]}))
    return {"search_query": new_query, "retries": state["retries"] + 1}


def generate(state: State):
    return {"answer": generate_answer(state["question"], state["chunks"])}


def give_up(state: State):
    return {"answer": NO_ANSWER}


def decide(state: State):
    distance = state["best_distance"]
    if not state["chunks"]:
        return "give_up"
    if distance is not None and distance > MAX_DISTANCE:
        return "reword" if state["retries"] < 1 else "give_up"
    return "generate"


builder = StateGraph(State)
builder.add_node("rewrite", rewrite)
builder.add_node("search", search)
builder.add_node("reword", reword)
builder.add_node("generate", generate)
builder.add_node("give_up", give_up)

builder.add_edge(START, "rewrite")
builder.add_edge("rewrite", "search")
builder.add_conditional_edges("search", decide, ["generate", "reword", "give_up"])
builder.add_edge("reword", "search")  # this edge makes the loop
builder.add_edge("generate", END)
builder.add_edge("give_up", END)

graph = builder.compile()