"""Research assistant agent built with LangGraph: planner -> researcher -> responder."""
import operator
import os
import sys
from functools import cache
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from tools import TOOL_DECLARATIONS, TOOLS

load_dotenv()
MODEL = os.getenv("MODEL", "gemini-3.5-flash-lite")
MAX_STEPS = 3  # research rounds per question, so the loop always ends

SYSTEM = """You are a research assistant. Research the user's question with your tools: \
web_search for general facts and doc_retrieval for the local notes on AI agents, LangGraph and RAG. \
Call several tools at once when useful, and stop once you have enough information. \
In your final answer, cite sources inline as [1], [2] and end with a "Sources:" list of the \
URLs or file paths you used. If the tools found nothing useful, say so."""


class State(TypedDict):
    messages: Annotated[list, operator.add]  # Gemini Content objects stored as JSON dicts
    sources: Annotated[list, operator.add]
    steps: int
    wants_tools: bool


@cache
def client():
    # Reads GEMINI_API_KEY. Retries busy/rate-limit errors (429, 503) with backoff.
    retry = types.HttpRetryOptions(attempts=4, initial_delay=2, http_status_codes=[429, 500, 503])
    return genai.Client(http_options=types.HttpOptions(retry_options=retry))


def ask_gemini(messages, mode="AUTO"):
    """mode AUTO lets Gemini call tools; NONE forces a plain text answer."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode=mode)),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),  # the graph runs tools
    )
    resp = client().models.generate_content(
        model=MODEL, contents=[types.Content.model_validate(m) for m in messages], config=config
    )
    return resp, resp.candidates[0].content.model_dump(mode="json", exclude_none=True)


def planner(state: State):
    """Decide whether more research is needed and which tools to call."""
    resp, msg = ask_gemini(state["messages"])
    if resp.function_calls:
        return {"messages": [msg], "wants_tools": True}
    return {"wants_tools": False}  # nothing to look up, the responder answers


def researcher(state: State):
    """Run every tool call the planner asked for."""
    parts, sources = [], []
    for call in types.Content.model_validate(state["messages"][-1]).parts:
        if call.function_call:
            fc = call.function_call
            print(f"  [tool] {fc.name}({fc.args.get('query')!r})")
            try:
                text, found = TOOLS[fc.name](**fc.args)
                sources += found
                response = {"result": text}
            except Exception as e:
                # Report the failure to Gemini so it can try the other tool or explain, instead of crashing.
                print(f"  [tool] {fc.name} failed: {e}")
                response = {"error": f"{fc.name} failed ({e}). Use another tool or answer with what you have."}
            parts.append(types.Part.from_function_response(name=fc.name, response=response, id=fc.id))
    reply = types.Content(role="user", parts=parts).model_dump(mode="json", exclude_none=True)
    return {"messages": [reply], "sources": sources, "steps": state["steps"] + 1}


def responder(state: State):
    """Write the final answer with citations."""
    nudge = user_msg("Research is finished. Write the final answer to my question now from the results above. Do not call any tools.")
    _, msg = ask_gemini(state["messages"] + [nudge], mode="NONE")
    return {"messages": [nudge, msg]}


def after_planner(state: State):
    return "researcher" if state["wants_tools"] else "responder"


def after_researcher(state: State):
    return "planner" if state["steps"] < MAX_STEPS else "responder"


def build_graph(checkpointer=None):
    g = StateGraph(State)
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    g.add_node("responder", responder)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", after_planner, ["researcher", "responder"])
    g.add_conditional_edges("researcher", after_researcher, ["planner", "responder"])
    g.add_edge("responder", END)
    return g.compile(checkpointer=checkpointer)


def user_msg(text):
    return {"role": "user", "parts": [{"text": text}]}


def answer_text(state):
    return "".join(p.get("text", "") for p in state["messages"][-1]["parts"] if not p.get("thought"))


def main():
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        sys.exit("No Gemini API key found. Copy .env.example to .env and add your GEMINI_API_KEY.")
    # Each thread_id is a separate conversation saved in SQLite, so it survives restarts.
    thread = sys.argv[1] if len(sys.argv) > 1 else "default"
    config = {"configurable": {"thread_id": thread}}
    with SqliteSaver.from_conn_string("checkpoints.db") as saver:
        graph = build_graph(saver)
        saved = graph.get_state(config).values.get("messages", [])
        print(f"Thread '{thread}' with {len(saved)} saved messages. Commands: sources, quit")
        while (q := input("\nYou: ").strip()) != "quit":
            if q == "sources":
                print("\n".join(sorted(set(graph.get_state(config).values.get("sources", [])))) or "No sources yet.")
            elif q:
                try:
                    result = graph.invoke({"messages": [user_msg(q)], "steps": 0}, config)
                    print("\nAgent:", answer_text(result) or "(no answer came back, please ask again)")
                except errors.APIError as e:
                    print(f"\nGemini API error ({e.code}): {e.message.rstrip('.')}. Please try again.")


if __name__ == "__main__":
    main()
