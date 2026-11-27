# mevzuat-rag

Question answering over Turkish legislation with article-level citations.
Ask *"Deneme süresi en fazla kaç ay olabilir?"* and get an answer that cites
**İşK m.15**, or an explicit "not found" when the laws don't cover it.

> Status: ingestion, retrieval, query rewriting and cited answers work end to end
> and are evaluated; FastAPI + web UI + Docker image are done. Public deployment is next.

**Results on the 35-question eval set:** the right article is in the top 5 for
31/31 answerable questions, every answer cites a correct article, and all 4
questions the laws can't answer get "not found" instead of a made-up answer.

## Corpus

Six laws from [mevzuat.gov.tr](https://www.mevzuat.gov.tr) (legislation texts are
not protected by copyright, FSEK m.31): İş Kanunu, Türk Borçlar Kanunu,
Türk Medeni Kanunu, KVKK, Tüketicinin Korunması Hakkında Kanun, Türk Ticaret
Kanunu. **3,498 articles → 3,664 chunks.**

## Pipeline

```
fetch.py   mevzuat.gov.tr HTML  ->  data/raw/*.html
parse.py   HTML                 ->  articles (madde, title, fıkras, section, repealed flag)
chunk.py   articles             ->  chunks (one per article, long ones split on fıkra boundaries)
index.py   chunks               ->  bge-m3 embeddings -> Postgres/pgvector (HNSW) + Turkish tsvector
rewrite.py question             ->  same question in the law's vocabulary (Claude, structured output)
search.py  query                ->  top-k articles (dense, FTS, BM25, hybrid RRF, rewrite variants)
answer.py  question             ->  rewrite -> top-5 articles -> Claude answer with API citations
evaluate.py         retrieval metrics: hit@1, recall@5, MRR@10 per method
evaluate_answers.py end-to-end: cites gold article, quotes are real, refuses unanswerable
```

## Retrieval results

`eval/questions.jsonl`: 31 answerable questions written in everyday language
(not copied from the law text), each with a hand-checked gold article, plus 4
questions the corpus cannot answer (used for refusal tests). Six laws, 3,664 chunks.

| method | hit@1 | recall@5 | MRR@10 | ms/query |
|---|---|---|---|---|
| **dense (bge-m3)** | **0.81** | **0.90** | **0.85** | 53 |
| Postgres FTS (`ts_rank_cd`) | 0.19 | 0.32 | 0.27 | 17 |
| BM25 (Snowball Turkish stemmer) | 0.42 | 0.65 | 0.54 | 2 |
| hybrid: dense + BM25, RRF | 0.65 | 0.84 | 0.74 | 50 |
| hybrid: dense + FTS, RRF | 0.42 | 0.77 | 0.58 | 68 |

**Hybrid search did not help here, and the reasons are specific:**
- Questions are phrased the way people talk ("eşim beni aldattı", "maaşım yatmazsa"),
  the law says "zina" and "ücret ödenmezse". Keyword methods can't bridge that; dense can.
- Postgres `ts_rank_cd` has no IDF, so "gün" weighs as much as "cayma"; BM25 fixes
  that (0.19 → 0.42 hit@1) but is still far behind dense.
- With RRF (k=60) the top ranks score almost the same (1/61 vs 1/62), so even a
  keyword list weighted at 0.1 reorders dense's correct first hit: hit@1 drops
  0.81 → 0.74 at weight 0.1 and → 0.65 at 0.25+.

Decision: **dense is the default**; hybrid stays in the code as a measured baseline.
Keyword search likely matters for queries that name exact references ("TBK 344",
"kefalet") — the current set has none, so that is the next thing to add to the eval
rather than an assumption to build on. Caveat: with 31 questions, one question is
3.2 points; differences smaller than that are noise.

Remaining dense misses: q09 "maaşım zamanında yatmazsa" (rank 8), q22 "kaç yaşında
reşit olunur" (rank 10; the law says "ergin"), q27 "iade" vs "cayma hakkı" (rank 6).
All three are the same failure: everyday word vs legal term.

## Query rewriting

Claude (`claude-opus-5-5`, effort `low`, Pydantic structured output) rewrites the
question in the law's vocabulary before dense search: "iade" → "mesafeli sözleşme,
cayma hakkı", "eşim beni aldattı" → "zina sebebiyle boşanma". The prompt forbids
article and law numbers, otherwise the eval would measure the model's memory, not
retrieval. Rewrites are cached (`eval/cache/`), so the eval is free to re-run and
deterministic.

| method | hit@1 | recall@5 | MRR@10 |
|---|---|---|---|
| dense, original question | 0.81 | 0.90 | 0.85 |
| dense, strict rewrite (terms only, no answer) | 0.87 | 0.97 | 0.92 |
| **dense, rewrite** | **0.94** | **1.00** | **0.96** |
| RRF(original, rewrite) | 0.90 | 0.97 | 0.94 |

**Where the gain comes from.** Reading the rewrites showed some contain the answer
("kaç yaşında reşit olunur?" → "erginlik yaşı *on sekiz* yaşın doldurulması"), which
is the HyDE effect: searching with a hypothetical answer. A strict prompt that forbids
answers separates the two effects: vocabulary mapping alone gives 0.81 → 0.87 hit@1,
the model's remembered answer adds the rest (→ 0.94).

The answer path uses the plain rewrite. The risk (a wrongly remembered answer steering
search) is bounded: the final answer is written only from retrieved articles and
every claim carries a checkable quote, so a wrong memory leads to a "not in these
articles" answer, not a wrong one. Cost: one extra `low`-effort call, ~2.4 s.

## Answers with citations

Each of the top-5 retrieved articles goes to Claude as its own `document` block with
`citations` enabled; the full article is sent, not just the matching chunk. The
API returns every claim with the exact span it quotes (`cited_text`, `document_index`),
so citations point to real text and can be checked mechanically, unlike asking the
model to "write [1]". If the articles don't answer the question, the model must reply
with a fixed sentence, which the eval detects. Server-side fallback
(`fallbacks: "default"`) is on, so a false-positive safety decline is retried on
another model instead of failing.

| check (`evaluate_answers.py`) | result |
|---|---|
| answerable questions answered | 31/31 |
| answer cites a gold article | 31/31 |
| every quoted span exists in the cited article | 34/35 → bug found, fixed |
| unanswerable questions refused ("not found") | 4/4 |
| cost for 35 answers (Opus 5.5) | ≈ $1.14 |

The one failed quote check was a real bug: article numbers can contain a slash
("TKHK m.57/A") and the code split chunk citations at "/", so a quote from m.57/A
was attributed to m.57. Citations now come from the article record. (Retrieval
metrics were unaffected: no gold article has such a number.)

Examples worth reading in `eval/results/answers.jsonl`: q30 (the law says the minimum
capital is 10.000 TL but can be raised by presidential decree; the answer says the
current amount may differ), q11 (rent cap: TÜFE rule plus the expired temporary 25%
cap, with dates), q19 (marriage age 17, 16 with a judge's permission).

Automated checks can't tell whether an answer is *right*; that still takes reading.
An LLM-as-judge step against short reference answers is the next eval addition.

## API and web UI

`api.py` (FastAPI) serves a single-file web UI and:

| endpoint | what | cost |
|---|---|---|
| `POST /api/ask` | rewrite → retrieve → cited answer | 2 Claude calls (≈ $0.03) |
| `GET /api/search?q=` | dense retrieval only | free |
| `GET /health` | checks the database | free |

In the UI every `[n]` opens the exact quoted span under the sentence, and each source
links to the article on mevzuat.gov.tr.

**A public demo of a paid API needs a spending guard:** per-IP limit
(`ASK_PER_IP_PER_HOUR`, default 10), a global daily cap (`ASK_DAILY_LIMIT`, default
150 ≈ $5/day), and an answer cache so repeated questions are free. Limits are in
memory, which is right for a single instance. Questions asked through the API are
not written to the eval cache (privacy; concurrent writes).

Found while testing locally: after a reboot the Postgres container was down and the
API returned a bare 500 that the UI showed as a JSON parse error. Now the container
restarts with the machine, a DB outage is a clean 503 with a readable message, the
UI copes with non-JSON error pages, and `/health` checks the database instead of
always saying ok.

**Docker image:** CPU-only torch on Linux (pinned via a uv index; the default wheel
bundles CUDA), the bge-m3 weights baked in, `HF_HUB_OFFLINE=1` at runtime. The model
repo's main branch ships its weights only as `pytorch_model.bin` (plus an unused
2.2 GB ONNX copy); a first version of the Dockerfile filtered for `*.safetensors`,
matched nothing, raised no error, and the container then failed at startup. The build
now downloads the exact files and **loads the model once offline during the build**,
so a missing file fails the build, not production.

## Design decisions

**Chunk by article, not by token count.** The article (madde) is the unit lawyers
cite and the unit the answer must point to. Fixed-size windows cut articles in
half and merge unrelated ones. Articles over 1,500 chars (139 of 3,498) are split
on fıkra boundaries, and each part keeps a precise citation such as `TKHK m.77/5-8`.

**Every chunk carries a header** (law, article, title, section). A fıkra like
"(2) Bu süre iki aydır." means nothing on its own, to the embedding model or to the LLM.

**Parsing real government HTML.** Problems found and handled:
- Each law ends with an amendment table and "işlenemeyen hükümler" (provisions of
  *other* laws) whose article numbers collide with the law's own; parsing stops there.
- Laws format titles differently (`<p>` vs `<h2>`; TTK uses list-like headings
  such as "a) Kollektif ve komandit şirketler").
- Repealed articles are a single "(Mülga: …)" line; they are flagged and left out of the index.
- Python's `str.capitalize()` mangles Turkish "İ" ("GEÇİCİ" → "Geçi̇ci̇").

**One result per article.** Split articles have several chunks; without collapsing
them, "kişisel verilerin yurt dışına aktarılması" returned four parts of KVKK m.9
as the top 4. Search over-fetches and keeps each article's best chunk.

**Observed gap: everyday words vs legal terms.** "Ürünü kaç gün içinde *iade*
edebilirim?" ranks TKHK m.48 6th; the same question with the legal term
"*cayma hakkı*" ranks it 1st. To be addressed with query rewriting and measured
in the evaluation.

**Local embeddings (BAAI/bge-m3).** Strong multilingual/Turkish retrieval, open
weights, no per-query cost, no data sent out.

## Run

```bash
docker compose up -d                       # Postgres 17 + pgvector on :5433
uv run python -m mevzuat_rag.fetch
uv run python -m mevzuat_rag.parse
uv run python -m mevzuat_rag.chunk
uv run python -m mevzuat_rag.index         # downloads bge-m3 (~2.3 GB) on first run
uv run python -m mevzuat_rag.search "deneme süresi en fazla kaç ay?"
uv run python -m mevzuat_rag.evaluate      # retrieval metrics for every method

cp .env.example .env                       # then put your ANTHROPIC_API_KEY in .env
uv run python -m mevzuat_rag.answer "İnternetten aldığım ürünü kaç gün içinde iade edebilirim?"
uv run python -m mevzuat_rag.evaluate_answers   # ~35 Claude calls, ≈ $1

uv run uvicorn mevzuat_rag.api:app         # web UI on http://localhost:8000

docker build -t mevzuat-rag .
docker run --rm -p 8000:8000 --env-file .env \
  -e DATABASE_URL=postgresql://rag:rag@host.docker.internal:5433/mevzuat mevzuat-rag
```
