# hindex — Index a directory for hybrid search

Index the given path (or current directory) so `turbovec_search` can find relevant code and docs.

```
/hindex [path]
```

**What to do:**

1. Resolve the path argument. If none given, use the current working directory.
2. Call the `turbovec_index` MCP tool with that path.
3. Report back: how many files and chunks were indexed, and any errors.

**Skip list:** `.git`, `node_modules`, `__pycache__`, `dist`, `build`, `.venv`

**Supported file types:** `.py` `.js` `.ts` `.tsx` `.go` `.rs` `.md` `.mdx`

**Note:** This does not replace your LSP. Use it to discover *where concepts are discussed*, not for symbol navigation.

$ARGUMENTS
