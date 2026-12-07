# Research Assistant Agent (LangGraph + Gemini)

A command-line research assistant built with LangGraph. Give it a topic and it plans which tools to use, searches Wikipedia and a small local knowledge base, and answers with cited sources. Conversations are saved to SQLite, so follow-up questions work, even after you restart the program.

## Features
- **3 nodes and conditional edges:** `planner` → `researcher` → `responder`. The planner decides whether research is needed, and the researcher loops back until there is enough information (at most 3 rounds).
- **2 tools, called through Gemini function calling:**
  - `web_search`: the Wikipedia search API (free, no key)
  - `doc_retrieval`: keyword search over the notes in `knowledge/`
- **Sources:** answers cite `[1]`, `[2]` and end with a sources list. Typing `sources` shows every source used in the conversation so far.
- **State persistence:** a SQLite checkpointer saves each conversation under a thread id.
- **Error handling:** a failing tool (for example, no internet) is reported back to the model, which then uses the other tool or explains the problem. A Gemini API error or a missing key prints a clear message instead of a crash.

## Setup
You need Python 3.10+ and a Gemini API key, which you can get free from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
git clone <this-repo-url>
cd sudu
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

Open `.env` and set `GEMINI_API_KEY`. To use a different Gemini model, set `MODEL` too.

## Usage
```bash
python agent.py            # uses the "default" conversation thread
python agent.py my-topic   # starts or resumes the thread called "my-topic"
```

Commands in the chat: `sources` lists the sources used so far, and `quit` exits.

What a session looks like (answer shortened):
```
Thread 'demo' with 0 saved messages. Commands: sources, quit

You: How does LangGraph keep state between turns, and who created it?
  [tool] doc_retrieval('LangGraph state checkpointer')
  [tool] web_search('LangGraph LangChain')

Agent: LangGraph saves the graph state after every step with a checkpointer [1] ...
Sources:
[1] knowledge/langgraph.txt
[2] https://en.wikipedia.org/wiki/LangChain

You: quit
```

If you run `python agent.py demo` again, the agent still remembers this conversation.

## Project structure
```
agent.py          LangGraph state, nodes, edges and the chat loop
tools.py          web_search, doc_retrieval and their Gemini declarations
knowledge/        local notes searched by doc_retrieval
WRITEUP.md        architecture, design decisions, improvements and a challenge
requirements.txt
```
