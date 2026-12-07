# Write-up: Research Assistant Agent

## 1. Architecture

```mermaid
graph TD
    START([start]) --> planner
    planner -.->|tool calls| researcher
    planner -.->|no tools needed| responder
    researcher -.->|steps < 3| planner
    researcher -.->|step limit reached| responder
    responder --> END([end])
```

| Node | Job |
|---|---|
| `planner` | Calls Gemini with the tools available. If Gemini asks for tools, the call is stored in state and the graph goes to `researcher`. Otherwise it goes straight to `responder`. |
| `researcher` | Runs each requested tool, records the sources and adds the results to the conversation. It loops back to `planner`, which can ask a follow-up search or decide it has enough. |
| `responder` | Calls Gemini with tool calling switched off (mode `NONE`) to write the final answer with `[n]` citations and a Sources list. |

**State** (`TypedDict`):
- `messages`: the Gemini conversation, appended to by each node with an `operator.add` reducer
- `sources`: every URL or file used, also appended
- `steps`: research rounds in the current question, reset each turn
- `wants_tools`: the planner's decision, read by the conditional edge

The compiled graph uses a `SqliteSaver` checkpointer. Each run of `python agent.py <thread>` resumes that thread's saved state, so the agent remembers earlier questions after a restart.

## 2. Design decisions and trade-offs
- **Gemini SDK directly instead of LangChain wrappers.** Fewer dependencies and less code. Tool calling uses Gemini's native function declarations. Automatic function calling is switched off so that the graph, not the SDK, runs the tools. The trade-off is that switching to another LLM means rewriting `ask_gemini`.
- **Separate planner and responder.** Each node has one job, and the final answer is always written with tools disabled, so it can't end on a dangling tool call. The cost is one extra model call when no research is needed, because the planner's draft is discarded. In testing, `gemini-3.5-flash-lite` sometimes ignored the "no tools" mode and asked for yet another search, copying the tool-call pattern from the history. The responder now also adds a short "research is finished, answer now" message, which fixed it.
- **Bounded loop (`MAX_STEPS = 3`).** This stops a model that keeps searching from running forever. After three rounds the responder answers with what it has.
- **Wikipedia API for web search.** It's free, needs no key and returns real URLs, which makes the sources checkable. The trade-off is that Wikipedia covers less than a general web search engine.
- **Keyword search for local docs.** It's simple and needs no embeddings model. It misses synonyms that vector search would catch.
- **Messages stored as JSON dicts in state.** They are serialized cleanly by the SQLite checkpointer (see section 4).

## 3. What I'd improve with more time
- Vector search (embeddings) for `doc_retrieval`, plus a way to add your own documents
- A general web search API (Tavily, Brave) next to Wikipedia, and fetching full pages rather than snippets
- Streaming output and a small web UI, for example in Streamlit
- Summarizing old turns when a conversation gets long, to keep requests small
- Tests with a mocked model in CI, and an evaluation set to measure answer quality and citation accuracy
- Rolling back a half-finished turn when the API still fails after retries (busy and rate-limit errors are already retried with backoff)
- Filtering off-topic Wikipedia hits before they reach the model; Wikipedia's search sometimes returns unrelated pages for question-style queries

## 4. Challenge: keeping Gemini's conversation intact in the checkpoint
Gemini's responses are `Content` objects that can carry a binary `thought_signature`. Gemini expects that signature back unchanged in later requests that continue a tool-calling exchange. Storing the objects directly in LangGraph state worked, but the SQLite checkpointer warned that deserializing unregistered `google.genai` types will be blocked in a future LangGraph version.

**Solution:** each node converts Gemini's response with `model_dump(mode="json")` before putting it in state. The bytes become base64 text, and everything is plain JSON. Before each Gemini call the dicts are rebuilt with `types.Content.model_validate`. I checked that the signature survives `model_dump` / `model_validate` byte for byte, and that a restarted process reloads the full conversation from SQLite. The checkpoint now holds only plain data, so it doesn't rely on LangGraph deserializing Gemini's own classes.
