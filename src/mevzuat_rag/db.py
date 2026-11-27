"""Postgres + pgvector connection and schema."""

import os

import psycopg
from pgvector.psycopg import register_vector

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://rag:rag@localhost:5433/mevzuat")
EMBED_DIM = 1024  # bge-m3 dense vector size

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS chunks;
CREATE TABLE chunks (
    id          text PRIMARY KEY,
    article_id  text NOT NULL,
    citation    text NOT NULL,
    law_no      text NOT NULL,
    law_short   text NOT NULL,
    law_name    text NOT NULL,
    title       text NOT NULL,
    section     text NOT NULL,
    fikra_from  int  NOT NULL,
    fikra_to    int  NOT NULL,
    url         text NOT NULL,
    header      text NOT NULL,
    body        text NOT NULL,
    text        text NOT NULL,
    embedding   vector({EMBED_DIM}) NOT NULL,
    -- Keyword side of hybrid search (used from day 3). Postgres ships a Turkish
    -- stemmer, so "sözleşmesini" and "sözleşme" match.
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('turkish', text)) STORED
);

-- HNSW: approximate nearest-neighbour index. Exact search over 3.6k rows would
-- also be fast, but this is what a real corpus needs, so it is set up now.
CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX chunks_article_idx ON chunks (article_id);
"""


def connect() -> psycopg.Connection:
    conn = psycopg.connect(DATABASE_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn
