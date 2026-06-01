---
description: Index a directory (codebase or wiki) for hybrid semantic search. Chunks code by function/class via tree-sitter, markdown by headers.
---

Index the given path for hybrid search so `/turbovec-search:hsearch` can find relevant code and docs.

**Usage:** `/turbovec-search:hindex [path]`

**Steps:**
1. Resolve the path from `$ARGUMENTS`. If empty, use the current working directory.
2. Call the `turbovec_index` MCP tool with that path.
3. Report: files indexed, total chunks, any errors encountered.

**Skipped dirs:** `.git`, `node_modules`, `__pycache__`, `dist`, `build`, `.venv`

**Supported extensions:** `.py` `.js` `.ts` `.tsx` `.go` `.rs` `.md` `.mdx`

**Important:** This is for concept/semantic discovery — not a replacement for your LSP. Use your LSP for go-to-definition and find-references.

$ARGUMENTS
