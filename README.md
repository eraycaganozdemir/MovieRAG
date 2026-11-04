# MovieRAG: Retrieval-Augmented Generation over 41K Movies

A two-stage retrieval-augmented question-answering system for movies. Given a natural-language question ("Who directed Inception?", "A sci-fi movie about astronauts traveling through a wormhole"), it retrieves relevant films, re-ranks them, and generates a grounded answer with a small open LLM. The notebook also evaluates the system end to end: retrieval metrics, ablations, RAG-quality scores, and a diary of failure cases with fixes.

Everything is in one notebook, [`MovieRAG.ipynb`](MovieRAG.ipynb), written to run on a Google Colab GPU (Tesla T4, ~15.6 GB VRAM).

## Pipeline

```
question
   │  BGE query prefix + embedding (BAAI/bge-base-en-v1.5, 768-d, normalized)
   ▼
FAISS IndexFlatIP (exact cosine search over 41,367 movies)  →  top-20 candidates
   │
   ▼
Cross-encoder re-ranking (BAAI/bge-reranker-base)           →  top-5 documents
   │
   ▼
Qwen2.5-3B-Instruct (4-bit NF4) answers using only the retrieved documents
```

Each movie is turned into one document: `Title: <title> (<year>) | Genres: ... | Director: ... | Cast: ... | Overview: <text>` (fields are only included when present, so `Director: None` never pollutes the embeddings).

## Results

Evaluated on a hand-built test set of 30 queries: 27 answerable and 3 unanswerable. Categories: 14 standard, 9 adversarial, 4 sequel-confusion, 3 unanswerable.

| Metric | Bi-encoder only | + cross-encoder re-ranking |
|---|---|---|
| Recall@5 | 0.7037 | **0.8519** |
| MRR | 0.5930 | **0.7235** |

RAG-quality scores (RAGAS with a Qwen2.5-7B-Instruct judge, 4-bit): faithfulness **0.7333**, context relevance **0.7694**, answer relevance **0.6840**.

## Ablations

**A. Embedding model size** (retrieve 20, then re-rank):

| | bge-small-en-v1.5 | bge-base-en-v1.5 |
|---|---|---|
| Dimensions | 384 | 768 |
| Encoding time (41K docs) | 135.3 s | 406.7 s |
| Recall@5 | 0.7407 | **0.8519** |
| MRR | 0.6389 | **0.7235** |

**B. How many candidates to re-rank (k):**

| | k=5 | k=10 | k=20 |
|---|---|---|---|
| Recall@5 | 0.7037 | 0.7778 | **0.8519** |
| MRR | 0.6481 | 0.6790 | **0.7235** |
| Mean latency | 85 ms | 170 ms | 343 ms |

More candidates give a better final ranking, and latency grows roughly linearly with k.

**C. Prompt design** (Qwen2.5-3B-Instruct):

| | Permissive prompt | Strict prompt |
|---|---|---|
| Faithfulness (answerable queries) | 0.7687 | 0.7333 |
| Hallucinated answers on the 3 unanswerable queries | 3 of 3 (100%) | **0 of 3 (0%)** |
| Refusal rate on unanswerable queries | 0% | **100%** |

The strict prompt slightly lowers faithfulness on answerable queries but stops the model from inventing answers when the data has none.

## Data

- **Source:** TMDB-derived `movies_metadata.csv` (45,466 rows) and `credits.csv` (the Kaggle "The Movies Dataset" files). They are **not included** in this repository.
- **Cleaning:** 45,466 → **41,367** movies. 6 rows without a title were dropped, 959 without an overview were dropped, and 3,134 duplicate titles were collapsed (keeping the longer overview).
- **Field coverage after parsing:** release year 100%, genres 95.0%, director 98.1%, cast 94.6%.
- **Document length:** mean 82.5 whitespace tokens (max 215), well inside the 512-token window of BGE.
- **Indexing:** about 472 s on a T4 (88 docs/s). The exact FAISS index is ~127 MB, so it is created by the notebook rather than stored here. FAISS exact search is used because at 41K vectors an approximate index would add nothing.

## Failure diary

Five failure cases were analyzed with evidence, four of them with a before/after experiment:

| # | Query | Stage | What went wrong | Status |
|---|---|---|---|---|
| 1 | "A movie about a computer hacker who discovers reality is a simulation" | Retrieval + generation | *The Matrix* was in the corpus but not retrieved (the query's vocabulary differs from its overview). The 3B model still answered "The Matrix (1999)" from its own training knowledge, ignoring the strict prompt. | Working fix |
| 2 | A Turkish query: "Bir Zamanlar Anadolu'da hakkında ne biliyorsun?" | Generation | The correct film (*Once Upon a Time in Anatolia*) was retrieved at rank 3, but the model could not connect the Turkish title to the English document and refused to answer. | Partial fix (retrieval side) |
| 3 | "god father" (and other perturbations of "Godfather") | Bi-encoder | Retrieval only works when "godfather" stays one contiguous token. Word-splits ("god father", "god-father") and typos ("godfathar") retrieve unrelated films, because of how BGE's WordPiece tokenizer splits the word. 8 perturbations were tested. | Working fix |
| 4 | "Plot of the first Indiana Jones movie" | Cross-encoder | Sequel confusion: films with overlapping title vocabulary are mixed up, and the answer is a confident but wrong grounded answer. | No fix |
| 5 | "What is the plot of The Dark Knight?" | Data + generation | The 2008 film was dropped by the title-deduplication rule, and the model stitched together plot clauses from *The Dark Knight* (2011) and *The Dark Knight Rises* (2012) into an answer that matches neither. | Working fix |

## Limitations

- The test set is small (30 queries, 27 answerable), so differences of a few points are within noise.
- Ground truth is a single relevant title per query, so a retrieved film that is also a good answer is counted as a miss.
- The RAGAS judge is a 4-bit 7B model, so the RAG-quality scores are indicative, not precise.
- Some TMDB overviews are one or two words long, which gives retrieval no signal for those films (the shortest overview has 1 token).
- Sequel confusion (failure 4) remains unsolved.

## Running it

1. Open `MovieRAG.ipynb` in Google Colab and select a GPU runtime (a T4 is enough).
2. Upload `movies_metadata.csv` and `credits.csv` to `/content`.
3. Run all cells. The first cells install `sentence-transformers`, `faiss-cpu`, `transformers`, `accelerate`, `bitsandbytes`, `ragas`, `datasets` and `langchain-huggingface`.

All random seeds are fixed to 42.

> `requirements.txt` in this repository is a broad template and lists packages the notebook does not use (for example `llamaindex`). The Colab install cells in the notebook are the accurate list.

## Files

| File | Description |
|---|---|
| `MovieRAG.ipynb` | Data pipeline, indexing, retrieval, re-ranking, generation, ablations, evaluation, failure diary |
| `requirements.txt` | Broad template dependency list (see note above) |

## License

MIT
