import os
import sys
import time
import json
from typing import List, Dict, Any
from tabulate import tabulate

# Ensure local imports work
src_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, src_dir)

from ingestion import load_corpus
from chunking import NaiveChunker, SemanticChunker
from retrieval import BM25Retriever, TFIDFRetriever, HybridRetriever, RerankedHybridRetriever
from evaluation import build_relevance_labels, evaluate_query, aggregate_metrics, GROUND_TRUTH_QUERIES

def run_pipeline():
    data_dir = os.path.join(os.path.dirname(src_dir), "data")
    screenshots_dir = os.path.join(os.path.dirname(src_dir), "screenshots")
    os.makedirs(screenshots_dir, exist_ok=True)

    print("STEP 1: Loading corpus...")
    docs = load_corpus(data_dir)
    if not docs:
        print("Error: No documents found in data directory.")
        return

    print(f"Loaded {len(docs)} documents.")

    print("\nSTEP 2: Chunking...")
    # Config A chunks
    naive_chunker = NaiveChunker(chunk_size=500, overlap=50)
    all_naive_chunks = []
    for doc in docs:
        all_naive_chunks.extend(naive_chunker.chunk(doc.doc_id, doc.full_text))

    # Config B/C chunks
    semantic_chunker = SemanticChunker(min_chunk_size=150, max_chunk_size=800)
    all_semantic_chunks = []
    for doc in docs:
        all_semantic_chunks.extend(semantic_chunker.chunk(doc.doc_id, doc.full_text))

    print(f"Naive chunks: {len(all_naive_chunks)}")
    print(f"Semantic chunks: {len(all_semantic_chunks)}")

    print("\nSTEP 3: Building ground truth labels...")
    labeled_naive = build_relevance_labels(GROUND_TRUTH_QUERIES, all_naive_chunks)
    labeled_semantic = build_relevance_labels(GROUND_TRUTH_QUERIES, all_semantic_chunks)

    results = []

    # Helper to run config
    def evaluate_config(name, retriever, labeled_data, top_k=5, fetch_k=20):
        start_time = time.time()
        query_metrics = []
        
        for item in labeled_data:
            query = item["query"]
            relevant_ids = item["relevant_ids"]
            if not relevant_ids:
                continue
                
            if hasattr(retriever, 'hybrid'): # RerankedHybrid or Hybrid
                res = retriever.retrieve(query, top_k=top_k, fetch_k=fetch_k)
            else:
                res = retriever.retrieve(query, top_k=top_k)
                
            retrieved_ids = [c.chunk_id for c, _ in res]
            query_metrics.append(evaluate_query(query, retrieved_ids, relevant_ids, k=top_k))
            
        elapsed = time.time() - start_time
        agg = aggregate_metrics(query_metrics)
        return {
            "Configuration": name,
            "Chunks": len(labeled_data[0].get("all_chunks", [])), # Placeholder, handled differently
            "P@5": agg.get("p_at_k", 0),
            "R@5": agg.get("r_at_k", 0),
            "MRR": agg.get("mrr", 0),
            "NDCG@5": agg.get("ndcg_at_k", 0),
            "Hit@5": agg.get("hit_rate_at_k", 0),
            "Time(s)": elapsed
        }

    print("\nSTEP 4: Running 3 configurations...")
    
    # Config A: Naive + BM25
    bm25_naive = BM25Retriever(all_naive_chunks)
    res_a = evaluate_config("Naive + BM25", bm25_naive, labeled_naive)
    res_a["Chunks"] = len(all_naive_chunks)
    results.append(res_a)

    # Config B: Semantic + TF-IDF
    tfidf_semantic = TFIDFRetriever(all_semantic_chunks)
    res_b = evaluate_config("Semantic + TF-IDF", tfidf_semantic, labeled_semantic)
    res_b["Chunks"] = len(all_semantic_chunks)
    results.append(res_b)

    # Config C: Semantic + Reranked Hybrid
    bm25_semantic = BM25Retriever(all_semantic_chunks)
    hybrid_semantic = HybridRetriever(bm25_semantic, tfidf_semantic)
    reranked_hybrid = RerankedHybridRetriever(hybrid_semantic)
    res_c = evaluate_config("Semantic + Reranked Hybrid", reranked_hybrid, labeled_semantic, fetch_k=20)
    res_c["Chunks"] = len(all_semantic_chunks)
    results.append(res_c)

    print("\nSTEP 5: Comparison Table")
    headers = ["Configuration", "Chunks", "P@5", "R@5", "MRR", "NDCG@5", "Hit@5", "Time(s)"]
    table_data = [[r[h] for h in headers] for r in results]
    print(tabulate(table_data, headers=headers, tablefmt="grid", floatfmt=".4f"))

    print("\nSTEP 6: Per-query trace for Config C (first 5 queries)")
    trace_data = []
    top_k = 5
    for item in labeled_semantic[:5]:
        query = item["query"]
        relevant_ids = item["relevant_ids"]
        if not relevant_ids: continue
        
        res = reranked_hybrid.retrieve(query, top_k=top_k, fetch_k=20)
        retrieved_ids = [c.chunk_id for c, _ in res]
        metrics = evaluate_query(query, retrieved_ids, relevant_ids, k=top_k)
        
        print(f"\nQuery: {query}")
        print(f"Relevant IDs: {len(relevant_ids)}")
        print(f"Top-1 Hit: {'YES' if retrieved_ids and retrieved_ids[0] in relevant_ids else 'NO'}")
        print(f"NDCG@5: {metrics['ndcg_at_k']:.4f}")

    print("\nSTEP 7: Saving results...")
    summary_path = os.path.join(screenshots_dir, "results_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {summary_path}")

if __name__ == "__main__":
    run_pipeline()
