#!/bin/bash
# Setup script for colbert-search-ranking
# Creates environment and downloads MS MARCO Passage Ranking dataset

set -e

echo "=== ColBERT Search Ranking Pipeline Setup ==="
echo ""

# Step 1: Create virtual environment
echo "[1/3] Creating Python virtual environment..."
if [ ! -d ".venv" ]; then
    uv venv --python 3.13 .venv
else
    echo "  .venv already exists, skipping."
fi

# Step 2: Install dependencies
echo "[2/3] Installing dependencies..."
uv pip install \
    torch \
    numpy \
    pandas \
    scikit-learn \
    matplotlib \
    scipy \
    pyarrow \
    jupyterlab \
    ipywidgets \
    transformers \
    tokenizers \
    datasets \
    faiss-cpu \
    tqdm \
    ir-measures \
    pytrec-eval-terrier

# Step 3: Download MS MARCO Passage Ranking data
echo "[3/3] Downloading MS MARCO Passage Ranking dataset..."
mkdir -p data/raw

echo ""
echo "=== MANUAL DOWNLOAD REQUIRED ==="
echo ""
echo "MS MARCO data must be downloaded manually from the following URLs:"
echo ""
echo "  1. Collection (passages):"
echo "     https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz"
echo "     --> Extract to data/raw/collection.tsv"
echo ""
echo "  2. Training queries:"
echo "     https://msmarco.z22.web.core.windows.net/msmarcoranking/queries.tar.gz"
echo "     --> Extract to data/raw/queries.train.tsv, queries.dev.tsv, queries.eval.tsv"
echo ""
echo "  3. Training triples (qrels):"
echo "     https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.train.tsv"
echo "     --> Save to data/raw/qrels.train.tsv"
echo ""
echo "  4. Dev qrels:"
echo "     https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.tsv"
echo "     --> Save to data/raw/qrels.dev.tsv"
echo ""
echo "  5. Top-1000 BM25 dev results (for reranking):"
echo "     https://msmarco.z22.web.core.windows.net/msmarcoranking/top1000.dev.tar.gz"
echo "     --> Extract to data/raw/top1000.dev.tsv"
echo ""
echo "  6. Top-1000 BM25 train results (for hard negatives):"
echo "     https://msmarco.z22.web.core.windows.net/msmarcoranking/triples.train.small.tar.gz"
echo "     --> Extract to data/raw/triples.train.small.tsv"
echo ""
echo "Total download: ~3.5GB compressed, ~15GB extracted"
echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Download the data files listed above"
echo "  2. Run notebooks in order starting from 01_data_loading_and_exploration.ipynb"
echo "  3. Each notebook saves artifacts needed by subsequent notebooks"
echo "  4. Full pipeline takes ~3-4 hours on M4 Max"
echo ""
echo "  .venv/bin/jupyter lab notebooks/"
