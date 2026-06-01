import hashlib
import re
from pathlib import Path
from typing import Optional

from turbovec_plugin.backends.base import Chunk

# tree-sitter language map — populated lazily on first use
_TS_LANGUAGES: dict[str, object] = {}

_EXT_TO_LANG = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
}

_QUERY_TEMPLATES = {
    "python": "(function_definition name: (identifier) @name) @chunk (class_definition name: (identifier) @name) @chunk",
    "javascript": "(function_declaration name: (identifier) @name) @chunk (method_definition name: (property_identifier) @name) @chunk",
    "typescript": "(function_declaration name: (identifier) @name) @chunk (method_definition name: (property_identifier) @name) @chunk",
    "tsx": "(function_declaration name: (identifier) @name) @chunk (method_definition name: (property_identifier) @name) @chunk",
    "go": "(function_declaration name: (identifier) @name) @chunk (method_declaration name: (field_identifier) @name) @chunk",
    "rust": "(function_item name: (identifier) @name) @chunk (impl_item) @chunk",
}


def _get_ts_language(lang: str):
    if lang in _TS_LANGUAGES:
        return _TS_LANGUAGES[lang]
    try:
        import tree_sitter_python, tree_sitter_javascript, tree_sitter_typescript, tree_sitter_go, tree_sitter_rust
        from tree_sitter import Language

        mapping = {
            "python": tree_sitter_python.language(),
            "javascript": tree_sitter_javascript.language(),
            "typescript": tree_sitter_typescript.language_typescript(),
            "tsx": tree_sitter_typescript.language_tsx(),
            "go": tree_sitter_go.language(),
            "rust": tree_sitter_rust.language(),
        }
        for k, v in mapping.items():
            _TS_LANGUAGES[k] = Language(v)
    except Exception:
        return None
    return _TS_LANGUAGES.get(lang)


def _chunk_id(source: str, start: int, end: int) -> str:
    return hashlib.sha1(f"{source}:{start}:{end}".encode()).hexdigest()[:16]


def chunk_code(source: str, text: str, language: str) -> list[Chunk]:
    """Split source code into function/class chunks via tree-sitter."""
    lang_obj = _get_ts_language(language)
    if lang_obj is None:
        return [_fallback_chunk(source, text, language)]

    try:
        from tree_sitter import Parser, Query
        parser = Parser(lang_obj)
        tree = parser.parse(text.encode())
        query_src = _QUERY_TEMPLATES.get(language, "")
        if not query_src:
            return [_fallback_chunk(source, text, language)]

        query = Query(lang_obj, query_src)
        captures = query.captures(tree.root_node)

        chunks: list[Chunk] = []
        seen_ranges: set[tuple[int, int]] = set()
        chunk_nodes = captures.get("chunk", [])
        name_nodes = captures.get("name", [])

        name_by_range: dict[tuple[int, int], str] = {}
        for node in name_nodes:
            name_by_range[(node.start_byte, node.end_byte)] = node.text.decode()

        for node in chunk_nodes:
            start_byte, end_byte = node.start_byte, node.end_byte
            key = (start_byte, end_byte)
            if key in seen_ranges:
                continue
            seen_ranges.add(key)

            chunk_text = text[start_byte:end_byte]
            symbol = next(
                (v for (s, e), v in name_by_range.items() if start_byte <= s < end_byte),
                "",
            )
            chunks.append(Chunk(
                id=_chunk_id(source, node.start_point[0], node.end_point[0]),
                text=chunk_text,
                source=source,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                symbol=symbol,
                language=language,
            ))

        return chunks if chunks else [_fallback_chunk(source, text, language)]
    except Exception:
        return [_fallback_chunk(source, text, language)]


def _fallback_chunk(source: str, text: str, language: str, max_chars: int = 2000) -> list[Chunk]:
    """Paragraph-split fallback when tree-sitter parse fails."""
    if isinstance(_fallback_chunk.__wrapped__ if hasattr(_fallback_chunk, "__wrapped__") else None, list):
        pass
    chunks = []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    buf, start = [], 0
    char_count = 0
    for i, para in enumerate(paragraphs):
        buf.append(para)
        char_count += len(para)
        if char_count >= max_chars or i == len(paragraphs) - 1:
            joined = "\n\n".join(buf)
            chunks.append(Chunk(
                id=_chunk_id(source, start, i),
                text=joined,
                source=source,
                start_line=start,
                end_line=i,
                language=language,
            ))
            buf, char_count, start = [], 0, i + 1
    return chunks if chunks else [Chunk(id=_chunk_id(source, 0, 0), text=text, source=source, language=language)]


def chunk_markdown(source: str, text: str) -> list[Chunk]:
    """Split markdown by H1/H2/H3 headers, preserving header in each chunk."""
    header_re = re.compile(r"^(#{1,3}) .+", re.MULTILINE)
    positions = [(m.start(), m.group()) for m in header_re.finditer(text)]

    if not positions:
        return [Chunk(id=_chunk_id(source, 0, 0), text=text, source=source, language="markdown")]

    chunks = []
    for i, (start, header) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        chunk_text = text[start:end].strip()
        if not chunk_text:
            continue
        line_num = text[:start].count("\n") + 1
        chunks.append(Chunk(
            id=_chunk_id(source, line_num, line_num),
            text=chunk_text,
            source=source,
            start_line=line_num,
            symbol=header.lstrip("#").strip(),
            language="markdown",
        ))
    return chunks


def chunk_file(path: str | Path) -> list[Chunk]:
    """Dispatch to the right chunker based on file extension."""
    path = Path(path)
    text = path.read_text(errors="replace")
    source = str(path)

    if path.suffix in (".md", ".mdx", ".rst"):
        return chunk_markdown(source, text)

    lang = _EXT_TO_LANG.get(path.suffix.lower())
    if lang:
        return chunk_code(source, text, lang)

    return _fallback_chunk(source, text, "text")


def chunk_text(doc_id: str, text: str, max_chars: int = 1000) -> list[Chunk]:
    """Chunk a raw string (used for benchmark doc ingestion)."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    chunks, buf, char_count, start = [], [], 0, 0
    for i, para in enumerate(paragraphs):
        buf.append(para)
        char_count += len(para)
        if char_count >= max_chars or i == len(paragraphs) - 1:
            joined = "\n\n".join(buf)
            chunks.append(Chunk(
                id=f"{doc_id}:{start}",
                text=joined,
                source=doc_id,
                start_line=start,
                end_line=i,
            ))
            buf, char_count, start = [], 0, i + 1
    return chunks
