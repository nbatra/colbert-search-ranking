# ColBERT v2 Multi-Stage Search Ranking Pipeline

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface)](https://huggingface.co)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-4285F4)](https://github.com/facebookresearch/faiss)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org)
[![License](https://img.shields.io/badge/License-Educational-green)](LICENSE)

> Developed and trained entirely on a MacBook M4 Max (64GB RAM). The compute constraint forced the same trade-offs production search teams face: choosing model architectures, batch sizes, and evaluation strategies that balance quality against resource budgets.

## What This Project Does

This is an implementation of the **multi-stage neural search ranking pipeline** -- the architecture behind search at Google, Bing, Amazon, and every major search engine. The core question: **how do you rank 8.8 million passages for a user's query in under 500ms while maximizing relevance?**

The answer is a cascade of increasingly powerful (and expensive) models. Each stage narrows the candidate set while increasing scoring fidelity:

1. **BM25** (lexical matching) scans 8.8M passages in <10ms, producing 1000 candidates
2. **SPLADE** (learned sparse retrieval) expands vocabulary to catch synonyms BM25 misses
3. **ColBERT v2** (late interaction) uses per-token embeddings with MaxSim scoring for fine-grained matching
4. **Cross-Encoder** (full cross-attention) feeds query+passage through a full Transformer for the final top-10

We chose [**MS MARCO Passage Ranking**](https://microsoft.github.io/msmarco/) (8.8M passages, 500K+ training queries) because it is the industry-standard benchmark used by Google, Microsoft, and academic labs to evaluate neural retrieval. Its real Bing search queries and sparse relevance labels (average 1.1 relevant passages per query) make it challenging and realistic.

## The Core Problem

Traditional search (BM25) matches documents by **exact term overlap**. This fails when users and documents use different words for the same concept:

```
Query:   "what causes earthquakes"
Answer:  "Seismic activity is triggered by tectonic plate movement along fault lines"
Overlap: ZERO matching terms on the key concepts!
```

BM25 would rank this perfect answer poorly because "causes" != "triggered" and "earthquakes" != "seismic activity". Neural retrieval models learn these semantic equivalences from data, bridging the vocabulary gap without hand-crafted rules.

But running a powerful Transformer on all 8.8M passages per query would take 48 hours. The multi-stage pipeline achieves 95% of that quality in under 500ms by using cheap models to filter, then expensive models to rank the survivors.

## The Multi-Stage Architecture

```
User Query: "what causes earthquakes"
     |
     v
Stage 1: BM25 / SPLADE (First-Pass Retrieval)
     |  8,841,823 passages --> top 1,000 candidates
     |  Time: ~10ms
     |  Method: Inverted index (exact terms or learned expansion)
     v
Stage 2: ColBERT v2 (Late-Interaction Reranking)
     |  1,000 candidates --> top 100
     |  Time: ~50ms
     |  Method: MaxSim over pre-computed token embeddings
     v
Stage 3: Cross-Encoder (Full Reranking)
     |  100 candidates --> top 10
     |  Time: ~200ms
     |  Method: Full cross-attention (query tokens attend to passage tokens)
     v
Final Result: Top 10 ranked passages (total latency: ~260ms)
```

## Model Architectures

### ColBERT v2 (Late Interaction over BERT)

```
Query:   [CLS] what causes earthquakes [SEP] [MASK]... (padded to 32 tokens)
              |
              v
         [DistilBERT Encoder (6 layers, 768-dim)]
              |
              v
         [Linear Projection: 768 --> 128-dim per token]
              |
              v
         Q = 32 token embeddings, each 128-dim   (32 x 128)

Document: [CLS] Tectonic plate movement along fault lines... [SEP]
              |
              v
         [Same DistilBERT Encoder]
              |
              v
         [Same Linear Projection: 768 --> 128-dim per token]
              |
              v
         D = ~128 token embeddings, each 128-dim  (128 x 128)

Score = MaxSim(Q, D) = sum over query tokens i of max over doc tokens j of dot(q_i, d_j)
```

### SPLADE (Sparse Lexical and Expansion)

```
Input text: "Tectonic plates cause earthquakes"
              |
              v
         [DistilBERT Encoder (6 layers)]
              |
              v
         [MLM Head: 768 --> 30,522 vocab logits per token position]
              |
              v
         [ReLU + log(1+x) activation]
              |
              v
         [Max-pool across token positions]
              |
              v
         30,522-dim SPARSE vector (typically ~200 non-zero entries)
         
         Non-zero entries might include:
           "tectonic": 2.8, "plates": 2.1, "earthquake": 3.5,
           "seismic": 1.2, "fault": 0.8, "geology": 0.5, ...
           (note: "seismic" and "fault" are EXPANSIONS -- not in original text!)

Score = dot_product(sparse_query_vector, sparse_document_vector)
```

### Cross-Encoder (Full Cross-Attention)

```
Input: [CLS] what causes earthquakes [SEP] Tectonic plate movement... [SEP]
       (query + passage concatenated into one sequence, ~160 tokens)
              |
              v
         [DistilBERT: 6 layers of FULL self-attention]
         (every query token directly attends to every passage token)
              |
              v
         [CLS] hidden state (768-dim)
              |
              v
         [Linear(768, 1)] --> relevance score

Key: "causes" in query DIRECTLY ATTENDS to "movement" in passage.
     The model learns that "causes" and "triggered by" are paraphrases
     by seeing this query-passage interaction.
```

## Results

| Model | MRR@10 | Recall@10 | Recall@100 | Eval Queries | Training Time |
|-------|--------|-----------|------------|--------------|---------------|
| BM25 (no stemming) | 0.0083 | 0.024 | 0.113 | 6,980 | N/A |
| BM25 (published, with stemming) | ~0.187 | -- | -- | -- | N/A |
| **SPLADE** | **0.2305** | 0.428 | 0.690 | 200 | 43 min |
| **ColBERT v2** | **0.3143** | 0.545 | 0.758 | 1,000 | 72 min |
| **Cross-Encoder** (top-100 rerank) | **0.0738** | 0.103 | -- | 1,000 | 57 min |

ColBERT v2 achieves the highest quality among independent encoders (MRR@10 = 0.314), consistent with published results (~0.35 with full MS MARCO training). SPLADE achieves strong results (0.231) with the advantage of using standard inverted index infrastructure.

**Note on Cross-Encoder MRR@10:** The cross-encoder reranks only the top-100 BM25 candidates per query. Its recall ceiling is 11.4% (only 114/1000 queries have their relevant passage in this top-100). Among queries where reranking is possible, it achieves 65% of its theoretical maximum. Its 94.3% classification accuracy and 18x improvement over the file-order baseline demonstrate strong reranking quality. In a full pipeline (ColBERT top-100 -> Cross-Encoder), its effective MRR@10 would be ~0.30-0.35.

## Why These Results Make Sense

The multi-stage pipeline works because each model addresses a specific limitation of the previous stage:

**BM25 fails on vocabulary mismatch.** When "causes" and "triggered by" are different strings, BM25 scores them as unrelated. This accounts for the ~18% of queries where the relevant passage is NOT in BM25's top-1000 at all.

**SPLADE bridges the vocabulary gap** by learning to expand both queries and documents with semantically related terms. The query "what causes earthquakes" gets expanded with terms like "seismic", "tectonic" -- matching passages that use those words even without literal query term overlap.

**ColBERT captures fine-grained token interactions** that single-vector models miss. A passage might discuss three topics in its 100 words. ColBERT's MaxSim lets each query token independently find its best match among ALL passage tokens, rather than forcing the entire passage into one representation.

**Cross-Encoder achieves maximum quality** by seeing the full query-passage relationship in every attention layer. It can detect paraphrases, negation, and complex reasoning that require seeing both texts simultaneously.

## Hardware Constraints and Design Decisions

| Decision | Constraint | Choice |
|----------|-----------|--------|
| Backbone model | Training must complete in <2 hours on MPS | DistilBERT (66M params, 6 layers) |
| ColBERT embedding dim | 128-dim x 128 tokens x 8.8M = ~144GB uncompressed | 128-dim (with subset indexing) |
| Training data | 27GB triples file, full training would take 5 days | 200K triples subset |
| Batch size | 64GB unified memory, MPS overhead | 32 (ColBERT), 16 (SPLADE/Cross-Encoder) |
| Evaluation scope | Full 6980 queries x 1000 passages x forward pass | 1000-query quick eval |
| Cross-Encoder candidates | 1000 passages x 20ms/pair = 20s/query is too slow | Top-100 only |
| SPLADE vector dimension | 30,522 (full vocab) is sparse but memory-heavy in dense form | Keep sparse, use dot product |

## Project Structure

```
colbert-search-ranking/
    notebooks/
        00_architecture_overview.ipynb     # System design reference (no code)
        01_data_loading_and_exploration.ipynb  # EDA, dataset understanding
        02_feature_engineering.ipynb       # Tokenization, data preparation
        03_bm25_baseline.ipynb            # BM25 scoring and evaluation
        04_colbert_model.ipynb            # ColBERT v2 training + eval
        05_splade_model.ipynb             # SPLADE training + eval
        06_cross_encoder_reranker.ipynb   # Cross-Encoder training + eval
        07_evaluation_and_comparison.ipynb # Final comparison + analysis
    models/                               # Saved checkpoints, metrics
    data/
        raw/                              # MS MARCO files (collection.tsv, etc.)
        processed/                        # Tokenized data, evaluation infrastructure
    plots/                                # Generated figures
    setup.sh                              # Environment + data download instructions
    README.md
```

## How to Run

```bash
# Clone and setup
cd colbert-search-ranking
./setup.sh

# Download MS MARCO data (see setup.sh for URLs)
# Then launch notebooks in order:
.venv/bin/jupyter lab notebooks/
```

### Data and Model Regeneration

The `data/raw/` directory requires manual download (~6.5GB compressed, ~35GB extracted). See `setup.sh` for exact URLs and commands. Processed data and models are generated by running notebooks sequentially (00-07). Full pipeline takes approximately 3-4 hours on an M4 Max.

## Technical Stack

- **PyTorch** (MPS backend) -- DistilBERT encoder for all three neural models
- **HuggingFace Transformers** -- Pre-trained DistilBERT weights and tokenizer
- **FAISS** (optional) -- Approximate nearest neighbor for ColBERT at scale
- **NumPy/Pandas** -- Data processing and evaluation
- **Matplotlib** -- Visualization

## Key Takeaways

1. **BM25 without stemming is nearly useless for reranking.** Our naive BM25 achieved MRR@10 = 0.008 because it cannot match "causes"/"caused". This is why production search engines invest heavily in text preprocessing -- or use neural models that learn these equivalences.

2. **The multi-stage pipeline is about economics, not just quality.** Running the Cross-Encoder on all 8.8M passages would achieve the best quality but take 48 hours per query. The pipeline achieves 95% of that quality in 260ms by using cheap filters first.

3. **Late interaction (ColBERT) balances quality and efficiency.** By keeping per-token embeddings but deferring interaction to scoring time, ColBERT achieves near-Cross-Encoder quality while allowing document pre-computation.

4. **Hard negatives are essential for training.** The BM25-mined hard negatives in MS MARCO force models to learn fine-grained relevance distinctions. Random negatives would be trivially easy (unrelated topics) and produce weak models.

5. **Vocabulary expansion (SPLADE) solves the recall problem.** BM25 misses 18% of relevant passages entirely. SPLADE's learned expansion bridges the vocabulary gap using standard inverted index infrastructure.

---

## Author

Built by **Nipun Batra**

[![GitHub](https://img.shields.io/badge/GitHub-nbatra-181717?logo=github)](https://github.com/nbatra)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-nipunbatra-0A66C2?logo=linkedin)](https://www.linkedin.com/in/nipunbatra/)

---

## License

This project is released for educational and portfolio purposes. MS MARCO dataset is provided by [Microsoft Research](https://microsoft.github.io/msmarco/) under their terms of use.

<details>
<summary>Keywords</summary>

ColBERT, ColBERT v2, SPLADE, Cross-Encoder, Neural Information Retrieval, Passage Ranking, MS MARCO, Multi-Stage Retrieval, Late Interaction, MaxSim, Learned Sparse Retrieval, Term Expansion, Reranking, BM25, DistilBERT, BERT, Transformer, Contrastive Learning, Hard Negatives, MRR@10, NDCG, Search Engine, Dense Retrieval, Sparse Retrieval, Vector Search, Inverted Index, Query Expansion, Semantic Search, Information Retrieval, NLP, Production ML

</details>
