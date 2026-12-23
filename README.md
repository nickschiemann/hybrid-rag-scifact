# Hybrid retrieval and re-ranking on SciFact: an evaluated RAG system

[![tests](https://github.com/nickschiemann/hybrid-rag-scifact/actions/workflows/tests.yml/badge.svg)](https://github.com/nickschiemann/hybrid-rag-scifact/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Research question.** On biomedical claim retrieval, how much do hybrid search, chunking and cross-encoder re-ranking each add over a single retriever?

**Short answer** (300 test queries): hybrid BM25 + dense retrieval scored highest (nDCG@10 0.707 vs 0.672 dense, 0.665 BM25). The gain over BM25 holds after correcting for four comparisons; the gain over dense retrieval does not, so treat it as suggestive. A general-purpose re-ranker did not help.

A small retrieval-augmented generation (RAG) system over the BEIR SciFact corpus (5,183 biomedical abstracts).
It covers chunking, dense embeddings with an exact vector index, BM25, reciprocal-rank-fusion (RRF) hybrid search,
cross-encoder re-ranking, an evaluation on the 300 SciFact test queries, and answers with citations that can abstain.
No LangChain. Python 3.13, numpy and sentence-transformers; about 780 lines in `rag/` including docstrings.

## Architecture

```mermaid
flowchart LR
    C[SciFact corpus<br/>5,183 docs] --> K[Sentence-packed chunks<br/>128 tokens + title]
    K --> E[all-MiniLM-L6-v2<br/>normalized embeddings]
    E --> V[(Exact numpy index<br/>cached on disk)]
    C --> B[(BM25 inverted index)]
    Q[Query] --> QE[Embed query]
    QE --> V
    Q --> B
    V -->|dense top 100<br/>max over chunks| R[RRF fusion k=60]
    B -->|BM25 top 100| R
    R -->|hybrid top 100| X[Cross-encoder re-rank<br/>ms-marco-MiniLM-L6-v2<br/>top 50]
    X --> T[Top 5 passages]
    T --> L[LLM via get_llm<br/>Ollama qwen3:8b by default]
    L --> G[Citation check in code<br/>labels → doc ids<br/>abstain if none valid]
```

Module map:

| File | What it does |
|---|---|
| `rag/chunking.py` | Packs sentences into chunks under a token budget measured by the embedder's tokenizer; the title is in every chunk |
| `rag/index.py` | Exact dense search; each document scores by its best chunk; save/load with a fingerprint |
| `rag/bm25.py` | Okapi BM25 over an inverted index |
| `rag/fusion.py` | Reciprocal rank fusion |
| `rag/retriever.py` | Wires the systems together, builds or loads the dense cache, and runs re-ranking |
| `rag/evaluate.py` | Runs the four systems on the 300 test queries and writes `results/` |
| `rag/ablation.py` | Chunked vs unchunked dense retrieval |
| `rag/significance.py` | Paired bootstrap over the saved per-query scores |
| `rag/ask.py` | Grounded answer with citations and abstention; CLI with `--json` |
| `rag/llm.py` | Provider layer: Ollama (default) or Anthropic. Only the Ollama path has been run |
| `rag/download.py` | One-time download of the models and the SciFact zip |
| `tests/` | 23 tests that need no LLM, no model weights and no dataset |

Why exact search and not an approximate index: 21,218 chunk vectors of 384 dimensions take about 32 MB as float32.
Searching all of them is a single matrix-vector product, and the whole dense query (including encoding the query)
has a p50 of about 6 ms here. An approximate index (HNSW, FAISS) would add a dependency and some recall loss, for no
speed gain at this size. At millions of vectors I would switch to one.

Why RRF: BM25 scores and cosine similarities are on different scales. RRF uses only ranks, so it needs no score
normalization or weight tuning.

## How to run

```bash
git clone https://github.com/nickschiemann/hybrid-rag-scifact.git
cd hybrid-rag-scifact
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m rag.download                 # SciFact zip (~3 MB) and two models (~90 MB each)
.venv/bin/python -m pytest -q                    # unit tests, no LLM needed

.venv/bin/python -m rag.evaluate                 # writes results/retrieval.json and results/run_*.json (about 7 min on CPU)
.venv/bin/python -m rag.ablation                 # writes results/ablation.json
.venv/bin/python -m rag.significance             # writes results/significance.json

ollama pull qwen3:8b                             # default LLM provider is ollama
.venv/bin/python -m rag.ask "0-dimensional biomaterials show inductive properties." --json
```

`rag.ask --json` prints one JSON object: `answer`, `citations` (doc ids), `abstained`, and `retrieved` (the 5 doc ids
shown to the model). Exit code 0 on an answer or an abstention; 2 if the LLM call or its output fails.
The first run builds the dense index and stores it in `cache/`. Later runs load it. BM25 and the corpus are rebuilt in
memory each time `rag.ask` starts. To use Anthropic instead, set `LLM_PROVIDER=anthropic` and `LLM_MODEL`. That path
is not run or tested here.

## Results

SciFact test split, 300 queries, 5,183 documents. From `results/retrieval.json`, produced by `rag.evaluate`.
Latency is per query, batch size 1, CPU, after one warm-up call, with query encoding included.
The machine was shared with other work, so latency can vary by tens of percent.

| System | nDCG@10 | Recall@10 | MRR@10 | Recall@100 | p50 latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.6645 | 0.7849 | 0.6325 | 0.8892 | 0.70 | 0.84 |
| Dense (chunked, 128 tokens) | 0.6715 | 0.8129 | 0.6281 | 0.9427 | 5.77 | 6.94 |
| Hybrid (BM25 + dense, RRF) | **0.7071** | **0.8281** | **0.6740** | **0.9677** | 6.59 | 7.79 |
| Hybrid + cross-encoder re-rank (top 50) | 0.6918 | 0.8256 | 0.6573 | 0.9677 | 1015.38 | 1199.26 |

Recall@100 for the re-ranked system equals hybrid by construction: re-ranking only reorders the top 50, and the rest of
the list keeps hybrid order.

Paired bootstrap on nDCG@10 (`results/significance.json`; 10,000 resamples of the 300 queries):

| Comparison | Mean difference | 95% interval | 98.75% interval (Bonferroni, 4 comparisons) | Excludes 0 after correction? |
|---|---:|---:|---:|---|
| Hybrid − dense | +0.0356 | [+0.0055, +0.0650] | [−0.0022, +0.0725] | no (only uncorrected) |
| Hybrid − BM25 | +0.0427 | [+0.0211, +0.0647] | [+0.0144, +0.0706] | yes |
| Dense − BM25 | +0.0070 | [−0.0304, +0.0450] | [−0.0399, +0.0553] | no |
| Re-ranked − hybrid | −0.0153 | [−0.0450, +0.0133] | [−0.0525, +0.0221] | no |

`rag.significance` writes the uncorrected 95% intervals. The corrected column uses the same resamples with the
0.625th and 99.375th percentiles.

Ablation (`results/ablation.json`), dense retrieval only, same test queries:

| Dense variant | Vectors | nDCG@10 | Recall@10 | Recall@100 |
|---|---:|---:|---:|---:|
| One vector per document, truncated at 256 tokens | 5,183 | 0.6484 | 0.7883 | 0.9250 |
| 128-token sentence-packed chunks, max over chunks | 21,218 | 0.6715 | 0.8129 | 0.9427 |

71.6% of SciFact documents are longer than the encoder's 256-token window. The unchunked variant silently drops the
text past that point in every one of them. The chunk size of 128 was fixed before the first run and was not tuned.

Answer smoke test: `rag.ask` with Ollama qwen3:8b on 3 questions. This is a smoke test, not a measured answer quality:
- "What does the research say about statins and cholesterol?": answered, citing all 5 passages it was shown. This
  shows the citation mechanics work. It says nothing about whether each citation supports the sentence it is attached to.
- "What was the closing price of the Nikkei index last Tuesday?": abstained, no citations.
- "0-dimensional biomaterials show inductive properties.": abstained. The gold document for this claim ranks 6th with
  dense, 20th with hybrid and 48th with hybrid + re-rank, so it is outside the top 5 for every system. The passages shown
  did not contain the evidence, so abstaining was the right output for them. This was a retrieval miss, not a bad abstention.

### What the numbers say

- Hybrid has the highest score on all four metrics. Its nDCG@10 gain over BM25 (+0.043) holds after correction. Its gain
  over dense (+0.036) does not, so this data does not establish it. Dense alone is not clearly better than BM25.
- Re-ranking with the general-purpose MS MARCO cross-encoder did **not** improve results. nDCG@10 is 0.6918 vs 0.7071
  for hybrid, and the difference is not significant (interval includes zero). It does cost time: p50 goes from about 7 ms
  to about 1 s per query. I did not claim it helps, and I did not claim it lowers the score.
- Chunking helps dense retrieval on this data: nDCG@10 +0.023 (0.6484 → 0.6715), and Recall@100 +0.018.

## Limitations

- **`rag.ask` still re-ranks by default** although the evaluation gives no reason to: hybrid is at least as good and far
  faster. It reflects the pipeline as originally designed; making hybrid the default is the next change.
- **The chunking ablation has no interval.** The +0.023 is a point difference.
- **Small test set.** 300 queries and one benchmark. The bootstrap intervals above are the only uncertainty measure.
  Results for re-ranking and for dense vs BM25 are inconclusive.
- **Answer quality is not measured.** Three smoke-test questions only. There is no faithfulness or citation-precision
  evaluation. Citations are checked for validity (they must be among the shown passages) but not for support.
- **Abstention is the model's judgment.** There is no score threshold. The model can answer from weak passages, or abstain
  when the retriever missed the evidence (as with the 0-dimensional question).
- **Re-ranker only partly explored.** The stock model and a depth of 50 were fixed in advance. A biomedical re-ranker or
  a different depth might behave differently. I did not test either.
- **Latency is for a laptop CPU on a shared machine.** Numbers are indicative. The cross-encoder dominates the re-ranked
  latency at about 1 s per query.
- **Exact search only.** Fine at 21k vectors. It would need an ANN index at millions.
- **Possible training-data overlap.** The all-MiniLM-L6-v2 model card lists S2ORC among its training data. SciFact
  abstracts come from S2ORC. I did not check whether any SciFact documents were in the embedder's training set.
- **BM25 is basic.** Lowercased words, no stemming, no stopword list.
- **Chunks are sentence-packed with no overlap.** Sentences longer than the budget are split by word.
- **Only the Ollama path of the LLM layer has been run.** The Anthropic provider is untested here.

## References

- D. Wadden et al. (2020). *Fact or Fiction: Verifying Scientific Claims* (SciFact). [arXiv:2004.14974](https://arxiv.org/abs/2004.14974)
- N. Thakur et al. (2021). *BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models*. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663)
- S. Robertson, H. Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. [doi:10.1561/1500000019](https://doi.org/10.1561/1500000019)
- G. Cormack, C. Clarke, S. Büttcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. SIGIR. [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114)
- N. Reimers, I. Gurevych (2019). *Sentence-BERT*. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
- W. Wang et al. (2020). *MiniLM*. [arXiv:2002.10957](https://arxiv.org/abs/2002.10957)
- P. Bajaj et al. (2016). *MS MARCO*. [arXiv:1611.09268](https://arxiv.org/abs/1611.09268)

## Licences and data

- SciFact (BEIR copy, from the TU Darmstadt URL in `rag/download.py`): claims are CC BY 4.0. Abstracts in
  `corpus.jsonl` come from Semantic Scholar's S2ORC and are ODC-By 1.0, per the allenai/scifact LICENSE.md. Both
  require attribution. The data is not committed (`data/` is git-ignored).
- Models: `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L6-v2`, both Apache-2.0.
  Stored under `models/`, also git-ignored.

## Development

Built with AI assistance (Claude). Reported numbers come from the scripts and result files in this repository.

## Licence

Code: [MIT](LICENSE). Third-party models and datasets keep their own licences.
