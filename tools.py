"""Research tools: Wikipedia search and a small local knowledge base."""
import html
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"


def web_search(query: str) -> tuple[str, list[str]]:
    """Search Wikipedia (free, no key) and return the top snippets."""
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
        {"action": "query", "list": "search", "srsearch": query, "srlimit": 3, "format": "json"}
    )
    req = urllib.request.Request(url, headers={"User-Agent": "research-agent-demo/0.1"})
    with urllib.request.urlopen(req, timeout=10) as r:
        hits = json.load(r)["query"]["search"]
    if not hits:
        return f"No Wikipedia results for '{query}'.", []
    sources = ["https://en.wikipedia.org/wiki/" + h["title"].replace(" ", "_") for h in hits]
    text = "\n".join(
        f"[{src}] {h['title']}: {html.unescape(re.sub('<[^>]+>', '', h['snippet']))}" for h, src in zip(hits, sources)
    )
    return text, sources


def doc_retrieval(query: str) -> tuple[str, list[str]]:
    """Rank local notes by how many query words they contain."""
    words = set(re.findall(r"\w+", query.lower()))
    scored = []
    for path in KNOWLEDGE_DIR.glob("*.txt"):
        body = path.read_text(encoding="utf-8")
        score = len(words & set(re.findall(r"\w+", body.lower())))
        if score:
            scored.append((score, f"knowledge/{path.name}", body))
    if not scored:
        return f"No local notes match '{query}'.", []
    top = sorted(scored, reverse=True)[:2]
    return "\n\n".join(f"[{src}]\n{body}" for _, src, body in top), [src for _, src, _ in top]


TOOLS = {"web_search": web_search, "doc_retrieval": doc_retrieval}

# Declarations sent to Gemini so it can pick a tool and fill in the query.
TOOL_DECLARATIONS = [
    {
        "name": name,
        "description": desc,
        "parameters_json_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }
    for name, desc in [
        ("web_search", "Search Wikipedia. Use it for general facts, people, events and definitions."),
        ("doc_retrieval", "Search the local notes. Use it for questions about AI agents, LangGraph or RAG."),
    ]
]
