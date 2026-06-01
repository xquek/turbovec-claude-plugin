# hsearch — Hybrid semantic search over indexed codebase/wiki

Search the local index using your query. Combines BM25 keyword matching with vector similarity via RRF.

```
/hsearch <query>
```

**What to do:**

1. Take `$ARGUMENTS` as the search query.
2. Call the `turbovec_search` MCP tool with the query.
3. For each result, show:
   - Rank, source file + line range, symbol name (if any)
   - The matched text snippet (truncated if long)
4. After showing results, briefly summarise what you found and whether it answers the user's question.

**When to use this vs LSP:**
- Use `/hsearch` for: "where is X concept discussed?", "find auth-related code", "what docs mention rate limiting?"
- Use LSP (go-to-definition, find-references) for: precise symbol location, type info, call hierarchy

$ARGUMENTS
