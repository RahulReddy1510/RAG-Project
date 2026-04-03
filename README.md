# RAG Retrieval Optimization Pipeline

## Overview
This project implements a complete RAG (Retrieval-Augmented Generation) Retrieval Optimization pipeline for financial documents. It compares three different configurations to identify the most effective strategy for retrieving technical and legal clauses from PDF documents.

### Architecture Diagram
```mermaid
graph TD
    A[PDF Documents] --> B[Ingestion: fitz/PyMuPDF]
    B --> C1[Naive Chunker: Fixed Window]
    B --> C2[Semantic Chunker: Header+Paragraph Aware]
    
    C1 --> D1[Config A: BM25]
    C2 --> D2[Config B: TF-IDF]
    C2 --> D3[Config C: Hybrid RRF + Reranker]
    
    D1 --> E[Evaluation: P@5, R@5, MRR, NDCG@5, Hit@5]
    D2 --> E
    D3 --> E
```

## Setup Instructions
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Run Pipeline**:
   ```bash
   python src/pipeline.py
   ```
3. **Run Tests**:
   ```bash
   python -m pytest tests/ -v
   ```

## Evaluation Results

| Configuration | Chunks | P@5 | R@5 | MRR | NDCG@5 | Hit@5 |
|---------------|--------|-----|-----|-----|--------|-------|
| Naive + BM25 | 96 | 0.3200 | 0.3104 | 0.6200 | 0.3880 | 0.8000 |
| Semantic + TF-IDF | 59 | 0.3600 | 0.3681 | 0.5583 | 0.3966 | 0.8000 |
| Semantic + Hybrid + Rerank | 59 | 0.2800 | 0.2955 | 0.5417 | 0.3387 | 0.8000 |

## Metrics Explained
- **P@5 (Precision at K=5)**: The proportion of retrieved documents in the top 5 that are relevant.
- **R@5 (Recall at K=5)**: The proportion of all relevant documents that are captured in the top 5.
- **MRR (Mean Reciprocal Rank)**: Measures how early the first relevant document appears in the results.
- **NDCG@5 (Normalized Discounted Cumulative Gain)**: Measures the quality of the ranking, rewarding relevant documents at higher positions.
- **Hit@5**: The percentage of queries where at least one relevant document was found in the top 5.

## Trade-offs and Assumptions
- **CPU-only**: The system uses traditional ML (BM25, TF-IDF) instead of deep learning embeddings to ensure performance on standard hardware.
- **Keyword Reranker**: Reranking is based on term/bigram coverage. While fast, it might not capture complex semantic nuances as well as a Cross-Encoder.
- **Semantic Chunking**: Relies on regex patterns for header detection, which is highly effective for structured financial PDFs but may require tuning for different document formats.

## Production Upgrade Path
1. **Vector Database**: Replace the in-memory TF-IDF index with FAISS or ChromaDB.
2. **Dense Embeddings**: Use `sentence-transformers` (e.g., `multi-qa-mpnet-base-dot-v1`) for better semantic understanding.
3. **Neural Reranker**: Integrate a Cross-Encoder model (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`) for state-of-the-art reranking.
4. **LLM Synthesis**: Add a generation step (e.g., using GPT-4 or Claude 3) to summarize the retrieved chunks into a final answer.
