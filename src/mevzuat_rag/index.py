"""(Re)build the chunks table: embed every chunk and load it into Postgres.

Run: uv run python -m mevzuat_rag.index
"""

import time

from mevzuat_rag.chunk import load_chunks
from mevzuat_rag.db import SCHEMA, connect
from mevzuat_rag.embed import embed

COLUMNS = [
    "id", "article_id", "citation", "law_no", "law_short", "law_name", "title",
    "section", "fikra_from", "fikra_to", "url", "header", "body", "text", "embedding",
]


def main() -> None:
    chunks = load_chunks()
    print(f"embedding {len(chunks)} chunks...")
    t0 = time.time()
    vectors = embed([c.text for c in chunks], progress=True)
    print(f"embedded in {time.time() - t0:.0f}s")

    with connect() as conn:
        conn.execute(SCHEMA)
        with conn.cursor() as cur:
            with cur.copy(f"COPY chunks ({', '.join(COLUMNS)}) FROM STDIN") as copy:
                for c, v in zip(chunks, vectors):
                    copy.write_row([
                        c.id, c.article_id, c.citation, c.law_no, c.law_short, c.law_name,
                        c.title, c.section, c.fikra_from, c.fikra_to, c.url, c.header,
                        c.body, c.text, v,
                    ])
        n = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(f"loaded {n} rows into chunks")


if __name__ == "__main__":
    main()
