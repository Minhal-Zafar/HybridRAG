"""Clean the raw Kubernetes + LangChain docs and split them into chunks.

Reads corpus_raw/ (sparse git clones), writes data/chunks.jsonl:
{"id", "corpus", "title", "section", "url", "text"} per chunk.
"""
import json
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "corpus_raw"
OUT = ROOT / "data" / "chunks.jsonl"

K8S_DOCS = RAW / "k8s/content/en/docs"
K8S_EXAMPLES = RAW / "k8s/content/en/examples"
K8S_SECTIONS =["concepts", "tasks", "tutorials", "setup"]
LC_SRC = RAW / "langchain/src"
LC_SECTIONS = ["oss/langchain", "oss/langgraph", "oss/concepts"]

FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def front_matter(text):
    m = FRONT.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        k, sep, v = line.partition(":")
        if sep and not line.startswith(" "):
            meta[k.strip()] = v.strip().strip("\"'")
    return meta, text[m.end():]


def k8s_example(m):
    """Inline a {{% code_sample file="x.yaml" %}} as a fenced block (the YAML is what BM25 needs)."""
    f = K8S_EXAMPLES / m.group("file").lstrip("/")
    if not f.exists():
        return ""
    lang = m.group("lang") or f.suffix.lstrip(".")
    return f"\n```{lang}\n{f.read_text(encoding='utf-8').strip()}\n```\n"


def clean_k8s(body):
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    body = re.sub(
        r'\{\{[<%]\s*code_sample(?=[^}]*?file="(?P<file>[^"]+)")(?:[^}]*?language="(?P<lang>[^"]+)")?[^}]*[>%]\}\}',
        k8s_example, body)
    body = re.sub(r'\{\{<\s*glossary_tooltip[^>]*?text="([^"]*)"[^>]*>\}\}', r"\1", body)
    # Tooltips without text= show the term itself, e.g. term_id="init-container" -> "init container".
    body = re.sub(r'\{\{<\s*glossary_tooltip[^>]*?term_id="([^"]*)"[^>]*>\}\}',
                  lambda m: m.group(1).replace("-", " "), body)
    body = re.sub(r"\{\{[<%].*?[>%]\}\}", "", body, flags=re.S)  # other shortcodes: drop tag, keep inner text
    return body


def clean_langchain(body):
    # Inline the Python code-sample snippets, drop the JS ones.
    imports = dict(re.findall(r"^import (\w+) from '(/snippets/[^']+)';?$", body, re.M))
    body = re.sub(r"^import \w+ from '/snippets/[^']+';?$", "", body, flags=re.M)

    def inline(m):
        path = imports.get(m.group(1))
        if not path or m.group(1).endswith("Js"):
            return ""
        f = LC_SRC / path.lstrip("/")
        return f.read_text(encoding="utf-8") if f.exists() else ""

    body = re.sub(r"<(\w+)\s*/>", lambda m: inline(m) if m.group(1) in imports else m.group(0), body)
    body = re.sub(r"^[ \t]*:::js\n.*?^[ \t]*:::\n", "", body, flags=re.S | re.M)
    body = re.sub(r"^[ \t]*:::(python)?\n", "", body, flags=re.M)
    # JS/TS code blocks outside :::js (e.g. inside <CodeGroup> tabs)
    body = re.sub(r"^[ \t]*```(?:ts|js|tsx|jsx|typescript|javascript)\b.*?^[ \t]*```[ \t]*\n", "", body, flags=re.S | re.M)
    body = re.sub(r"@\[([^\]]+)\]", r"\1", body)  # Mintlify API-reference links
    body = re.sub(r"<img\b[^>]*>", "", body, flags=re.S)
    body = re.sub(r"</?[A-Z]\w*(\s[^<>]*)?/?>", "", body, flags=re.S)  # JSX components: keep inner text
    return body


def k8s_pages():
    for sec in K8S_SECTIONS:
        for f in sorted((K8S_DOCS / sec).rglob("*.md")):
            meta, body = front_matter(f.read_text(encoding="utf-8"))
            rel = f.relative_to(K8S_DOCS).with_suffix("").as_posix().removesuffix("/_index")
            yield "kubernetes", meta.get("title", f.stem), f"https://kubernetes.io/docs/{rel}/", clean_k8s(body)


def langchain_pages():
    for sec in LC_SECTIONS:
        for f in sorted((LC_SRC / sec).rglob("*.mdx")):
            meta, body = front_matter(f.read_text(encoding="utf-8"))
            if meta.get("noindex") == "true" or "changelog-js" in f.name:
                continue
            rel = f.relative_to(LC_SRC / "oss").with_suffix("").as_posix()
            url = f"https://docs.langchain.com/oss/python/{rel}"
            yield "langchain", meta.get("title", f.stem), url, clean_langchain(body)


def sections(body):
    """Split markdown at #/##/### headings outside code fences -> (breadcrumb, text).

    Own splitter because MarkdownHeaderTextSplitter strips line indentation (breaks Python code).
    """
    path, buf, fence = {}, [], False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        m = None if fence else re.match(r"(#{1,3}) +(.+)", line)
        if m:
            yield " > ".join(path[k] for k in sorted(path)), "\n".join(buf)
            level = len(m.group(1))
            path = {k: v for k, v in path.items() if k < level} | {level: m.group(2).strip()}
            buf = []
        else:
            buf.append(line)
    yield " > ".join(path[k] for k in sorted(path)), "\n".join(buf)


def chunk(pages):
    by_size = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)
    for corpus, title, url, body in pages:
        body = re.sub(r"\n{3,}", "\n\n", body).strip()
        n = 0
        for section, text in sections(body):
            for piece in by_size.split_text(text):
                piece = piece.strip()
                if len(piece) < 80:  # headings-only / empty fragments
                    continue
                n += 1
                yield {
                    "id": f"{corpus[:3]}:{url.split('/docs/')[-1].split('/oss/python/')[-1].strip('/')}#{n}",
                    "corpus": corpus,
                    "title": title,
                    "section": section,
                    "url": url,
                    # Breadcrumb in the text helps both BM25 and the embedder.
                    "text": f"{title}{' > ' + section if section else ''}\n\n{piece}",
                }


def main():
    OUT.parent.mkdir(exist_ok=True)
    rows = list(chunk([*k8s_pages(), *langchain_pages()]))
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate chunk ids"
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for c in ("kubernetes", "langchain"):
        sub = [r for r in rows if r["corpus"] == c]
        print(f"{c}: {len({r['url'] for r in sub})} pages, {len(sub)} chunks, "
              f"{sum(len(r['text']) for r in sub) / 1e6:.1f}M chars")


if __name__ == "__main__":
    main()
