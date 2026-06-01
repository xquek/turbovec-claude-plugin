---
description: Hybrid semantic search (BM25 + vector, merged via RRF) over indexed codebases and wikis. Use for concept discovery, not symbol navigation.
---

Search the local index with a natural language or keyword query.

**Usage:** `/turbovec-search:hsearch <query>`

**Steps:**
1. Take `$ARGUMENTS` as the search query.
2. Call the `turbovec_search` MCP tool with the query.
3. For each result display:
   - Rank · source file path · line range · symbol name (if code chunk)
   - Matched text snippet (truncated if long)
4. Briefly summarise what was found and whether it answers the question.

**When to use this vs your LSP:**
| This skill | LSP |
|---|---|
| "Find auth-related code" | Go to definition of `handleAuth` |
| "Where is rate limiting discussed?" | Find all references to `RateLimiter` |
| Concept/semantic discovery | Precise symbol navigation |

$ARGUMENTS
