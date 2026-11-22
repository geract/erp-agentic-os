import atexit
import os
import time

import psycopg
from openinference.instrumentation import Document, get_retriever_attributes
from pgvector.psycopg import register_vector

from agentic_os_harness import layout, telemetry

# 384 dimensions, so the chunks table keeps its column; multilingual because the erp corpus mixes
# Spanish and English (comments, seeds, i18n default :es).
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# fastembed's default batch of 256 pads to 512 tokens and costs ~3.3 GB of attention buffers per batch:
# the guides reindex paged out at 8 GB. 8 measured +97 MB at the same texts/s.
BATCH = 8
BOOKS = layout.HARNESS / (layout.profile().project.get("corpus") or f"corpus/{layout.profile().name}")
_model = None


def dsn() -> str:
    # One database per project: the chunks table carries no project, so two profiles never share one.
    return os.environ.get("AGENT_VECTOR_DB") or layout.profile().project.get("vector_db") or "dbname=agentic_os_harness"


def model():
    global _model
    if _model is None:
        from fastembed import TextEmbedding
        _model = TextEmbedding(MODEL)
        # onnxruntime aborts ("recursive_mutex lock failed") when its session dies during interpreter
        # teardown; dropping the model at atexit, before teardown, avoids it.
        atexit.register(release)
    return _model


def release():
    global _model
    _model = None


def embed(texts: list[str]) -> list:
    return list(model().embed(texts, batch_size=BATCH))


def connect():
    conn = psycopg.connect(dsn())
    register_vector(conn)
    return conn


def replace(kind: str, chunks: list[dict]) -> int:
    vectors = embed([c["content"] for c in chunks]) if chunks else []
    with connect() as conn:
        conn.execute("delete from chunks where kind = %s", (kind,))
        with conn.cursor() as cur:
            cur.executemany("insert into chunks (source, kind, page, content, embedding) values (%s, %s, %s, %s, %s)",
                            [(c["source"], kind, c.get("page"), c["content"], v) for c, v in zip(chunks, vectors)])
    return len(chunks)


def counts() -> dict[str, int]:
    """Chunks per kind, to tell a stale index from the tree (675 comments indexed of 997 in it on 2026-11-08)."""
    with connect() as conn:
        return dict(conn.execute("select kind, count(*) from chunks group by kind").fetchall())


def document_attributes(rows: list[dict]) -> dict:
    return get_retriever_attributes(documents=[
        Document(id=str(r["id"]), content=r["content"], score=r["score"],
                 metadata={"source": r["source"], "kind": r["kind"], "page": r["page"]}) for r in rows])


def search(query: str, k: int = 8, kinds: list[str] | None = None) -> list[dict]:
    # research and recall were the one hop of a run Phoenix could not see: what was asked, what came back, how close.
    with telemetry.tracer().start_as_current_span("search", openinference_span_kind="retriever") as span:
        span.set_input(query)
        # Trace c615c360: this span took 2.94 s with the model already loaded, and nothing said where.
        started = time.monotonic()
        vector = embed([query])[0]
        span.set_attribute("embed_seconds", round(time.monotonic() - started, 3))
        sql = "select id, source, kind, page, content, 1 - (embedding <=> %s) as score from chunks"
        params: list = [vector]
        if kinds:
            sql += " where kind = any(%s)"
            params.append(list(kinds))
        sql += " order by embedding <=> %s limit %s"
        params += [vector, k]
        started = time.monotonic()
        with connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        span.set_attribute("query_seconds", round(time.monotonic() - started, 3))
        found = [{"id": r[0], "source": r[1], "kind": r[2], "page": r[3], "content": r[4], "score": float(r[5])} for r in rows]
        span.set_attributes(document_attributes(found))
        return found


def reindex(root: str) -> dict[str, int]:
    from agentic_os_harness.research import corpus
    counts = {"comment": replace("comment", corpus.comments(root) + corpus.ts_comments(root)),
              "project_doc": replace("project_doc", corpus.project_docs(root)),
              "commit": replace("commit", corpus.commits(root))}
    books = [c for pdf in sorted(BOOKS.glob("*.pdf")) for c in corpus.pdf_chunks(pdf)] if BOOKS.is_dir() else []
    counts["book"] = replace("book", books)
    # corpus/ is gitignored: the guides are copied in by hand from the rails/rails tarball at the Gemfile.lock tag,
    # and the ruby/ruby one at api/.ruby-version, whose language guide is .rdoc.
    guides = [c for p in sorted(BOOKS.rglob("*")) if p.suffix in (".md", ".rdoc")
              for c in corpus.markdown_chunks(p)] if BOOKS.is_dir() else []
    counts["guide"] = replace("guide", guides)
    if any(c.adapter == "ruby" for c in layout.components()):
        counts["rails_source"] = replace("rails_source", corpus.rails_source(root))
    return counts


if __name__ == "__main__":
    from agentic_os_harness import cli
    cli.load_env()
    print(reindex(layout.raw_root()))
