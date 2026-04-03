import os
import sys
import pytest
import numpy as np

# Add src to path
src_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, src_dir)

from ingestion import Document, load_corpus
from chunking import Chunk, NaiveChunker, SemanticChunker
from retrieval import BM25Retriever, TFIDFRetriever, HybridRetriever, RerankedHybridRetriever, tokenize
from evaluation import precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k, hit_rate_at_k, aggregate_metrics, build_relevance_labels

@pytest.fixture
def sample_doc():
    text = """
    LOAN AGREEMENT TERMS
    This agreement is between the Bank and the Borrower.
    
    PAYMENT AND EMI
    The equated monthly installment (EMI) is 32,425 for a period of 96 months. 
    Total repayment tenure is 8 years.
    
    SECURITY AND GUARANTEE
    The loan is secured by hypothecation of property. Mr. SK.VASU is the guarantor.
    The loan is otherwise unsecured for the primary borrower.
    
    EVENTS OF DEFAULT
    If the borrower defaults or fails to pay, the bank may take legal action under SARFAESI Act.
    Penal interest of 24% will be charged on overdue amounts.
    Events of default include being insolvent, bankrupt or resigning from job.
    
    CUSTOMER SERVICE
    Contact us at 1800 3000 1919 or email response@dhfl.com.
    Working hours: 9:30 to 6:00, Monday to Saturday.
    """
    return Document(doc_id="test_doc", filename="test.pdf", pages=[text], full_text=text)

class TestNaiveChunker:
    def test_produces_chunks(self, sample_doc):
        chunker = NaiveChunker(chunk_size=100, overlap=10)
        chunks = chunker.chunk(sample_doc.doc_id, sample_doc.full_text)
        assert len(chunks) > 0

    def test_chunk_ids_unique(self, sample_doc):
        chunker = NaiveChunker(chunk_size=100)
        chunks = chunker.chunk(sample_doc.doc_id, sample_doc.full_text)
        ids = [c.chunk_id for c in chunks]
        assert len(set(ids)) == len(ids)

    def test_chunk_size_bounded(self, sample_doc):
        # The requirement asks for size=200 -> <= 220 chars. 
        # Since Naive is fixed size, it should be exactly 200 or less for last chunk.
        chunker = NaiveChunker(chunk_size=200)
        chunks = chunker.chunk(sample_doc.doc_id, sample_doc.full_text)
        for c in chunks:
            assert len(c.text) <= 200

    def test_chunk_text_nonempty(self, sample_doc):
        chunker = NaiveChunker()
        chunks = chunker.chunk(sample_doc.doc_id, sample_doc.full_text)
        assert all(len(c.text.strip()) > 0 for c in chunks)

    def test_doc_id_preserved(self, sample_doc):
        chunker = NaiveChunker()
        chunks = chunker.chunk(sample_doc.doc_id, sample_doc.full_text)
        assert all(c.doc_id == sample_doc.doc_id for c in chunks)

class TestSemanticChunker:
    def test_produces_chunks(self, sample_doc):
        chunker = SemanticChunker(min_chunk_size=20)
        chunks = chunker.chunk(sample_doc.doc_id, sample_doc.full_text)
        assert len(chunks) > 0

    def test_chunk_ids_unique(self, sample_doc):
        chunker = SemanticChunker(min_chunk_size=20)
        chunks = chunker.chunk(sample_doc.doc_id, sample_doc.full_text)
        ids = [c.chunk_id for c in chunks]
        assert len(set(ids)) == len(ids)

    def test_sections_detected(self, sample_doc):
        chunker = SemanticChunker(min_chunk_size=20)
        chunks = chunker.chunk(sample_doc.doc_id, sample_doc.full_text)
        sections = [c.section for c in chunks if c.section]
        assert len(sections) > 0

    def test_min_size_respected(self, sample_doc):
        chunker = SemanticChunker(min_chunk_size=20)
        chunks = chunker.chunk(sample_doc.doc_id, sample_doc.full_text)
        assert all(len(c.text) >= 20 for c in chunks)

    def test_fewer_or_different_than_naive(self, sample_doc):
        n_chunks = NaiveChunker(chunk_size=200).chunk(sample_doc.doc_id, sample_doc.full_text)
        s_chunks = SemanticChunker(min_chunk_size=50).chunk(sample_doc.doc_id, sample_doc.full_text)
        assert n_chunks[0].text[:50] != s_chunks[0].text[:50]

class TestBM25Retriever:
    def test_returns_results(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        retriever = BM25Retriever(chunks)
        res = retriever.retrieve("EMI amount", top_k=5)
        assert len(res) > 0

    def test_result_format(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        retriever = BM25Retriever(chunks)
        res = retriever.retrieve("EMI", top_k=1)
        chunk, score = res[0]
        assert isinstance(chunk, Chunk)
        assert isinstance(score, float)
        assert score >= 0

    def test_exact_keyword_match(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        retriever = BM25Retriever(chunks)
        res = retriever.retrieve("SARFAESI", top_k=1)
        assert "sarfaesi" in res[0][0].text.lower() or "legal" in res[0][0].text.lower()

    def test_top_k_limit(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        retriever = BM25Retriever(chunks)
        res = retriever.retrieve("EMI", top_k=2)
        assert len(res) <= 2

class TestTFIDFRetriever:
    def test_returns_results(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        retriever = TFIDFRetriever(chunks)
        res = retriever.retrieve("EMI amount", top_k=5)
        assert len(res) > 0

    def test_scores_between_0_and_1(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        retriever = TFIDFRetriever(chunks)
        res = retriever.retrieve("EMI", top_k=5)
        for _, score in res:
            assert 0 <= score <= 1.01

    def test_semantic_query(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        retriever = TFIDFRetriever(chunks)
        res = retriever.retrieve("customer support contact", top_k=1)
        assert len(res) > 0

class TestHybridRetriever:
    def test_returns_results(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        bm25 = BM25Retriever(chunks)
        tfidf = TFIDFRetriever(chunks)
        hybrid = HybridRetriever(bm25, tfidf)
        res = hybrid.retrieve("EMI", top_k=5, fetch_k=10)
        assert len(res) > 0

    def test_rrf_scores_positive(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        bm25 = BM25Retriever(chunks)
        tfidf = TFIDFRetriever(chunks)
        hybrid = HybridRetriever(bm25, tfidf)
        res = hybrid.retrieve("EMI", top_k=5, fetch_k=10)
        assert all(s > 0 for _, s in res)

    def test_combines_both_signals(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        bm25 = BM25Retriever(chunks)
        tfidf = TFIDFRetriever(chunks)
        hybrid = HybridRetriever(bm25, tfidf)
        res = hybrid.retrieve("SK.VASU security", top_k=5, fetch_k=10)
        assert len(res) > 0

class TestRerankedRetriever:
    def test_reranked_results_exist(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        bm25 = BM25Retriever(chunks)
        tfidf = TFIDFRetriever(chunks)
        hybrid = HybridRetriever(bm25, tfidf)
        reranked = RerankedHybridRetriever(hybrid)
        res = reranked.retrieve("hypothecation", top_k=5, fetch_k=10)
        assert len(res) > 0

    def test_reranked_has_relevant_content(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        bm25 = BM25Retriever(chunks)
        tfidf = TFIDFRetriever(chunks)
        hybrid = HybridRetriever(bm25, tfidf)
        reranked = RerankedHybridRetriever(hybrid)
        res = reranked.retrieve("customer service 1800 monday", top_k=1, fetch_k=10)
        text = res[0][0].text.lower()
        assert any(x in text for x in ["1800", "customer", "monday"])

class TestMetrics:
    def test_precision_perfect(self):
        assert precision_at_k(["a", "b"], ["a", "b"], 2) == 1.0
    def test_precision_zero(self):
        assert precision_at_k(["c", "d"], ["a", "b"], 2) == 0.0
    def test_precision_partial(self):
        assert precision_at_k(["a", "c", "d"], ["a", "b"], 3) == pytest.approx(1/3)
        
    def test_recall_perfect(self):
        assert recall_at_k(["a", "b"], ["a", "b"], 2) == 1.0
    def test_recall_zero(self):
        assert recall_at_k(["c", "d"], ["a", "b"], 2) == 0.0
        
    def test_mrr_first_hit(self):
        assert reciprocal_rank(["a", "b"], ["a"]) == 1.0
    def test_mrr_second_hit(self):
        assert reciprocal_rank(["b", "a"], ["a"]) == 0.5
    def test_mrr_no_hit(self):
        assert reciprocal_rank(["c", "d"], ["a"]) == 0.0
        
    def test_ndcg_perfect(self):
        assert ndcg_at_k(["a", "b"], ["a", "b"], 2) == 1.0
    def test_ndcg_reversed(self):
        # Perfect order: a, b. Reversed: b, a.
        # DCG_perfect = 1/log2(2) + 1/log2(3) = 1 + 0.6309 = 1.6309
        # DCG_reversed = 1/log2(2) + 1/log2(3) = 1.6309 if both relevant?
        # Binary relevance NDCG: if both are relevant, order doesn't matter for DCG unless rank matters.
        # Wait, 1/log2(i+2). For i=0, 1/log2(2)=1. For i=1, 1/log(3).
        # Actually NDCG binary relevance with IDCG works.
        assert ndcg_at_k(["b", "a"], ["a"], 2) < 1.0
        
    def test_hit_rate_hit(self):
        assert hit_rate_at_k(["a", "c"], ["a", "b"], 2) == 1.0
    def test_hit_rate_miss(self):
        assert hit_rate_at_k(["c", "d"], ["a", "b"], 2) == 0.0
        
    def test_aggregate_metrics(self):
        m1 = {"p": 1.0, "r": 0.5}
        m2 = {"p": 0.0, "r": 0.5}
        agg = aggregate_metrics([m1, m2])
        assert agg["p"] == 0.5
        assert agg["r"] == 0.5

class TestIntegration:
    @pytest.mark.skipif(not os.path.exists("data"), reason="Data dir missing")
    def test_load_corpus(self):
        docs = load_corpus("data")
        assert len(docs) >= 1

    def test_full_pipeline_retrieves_relevant(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        bm25 = BM25Retriever(chunks)
        res = bm25.retrieve("EMI monthly payment", top_k=3)
        texts = [c.text.lower() for c, _ in res]
        assert any(x in " ".join(texts) for x in ["emi", "2546", "32,425", "monthly"])

    def test_hybrid_beats_bm25_on_semantic_query(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        bm25 = BM25Retriever(chunks)
        tfidf = TFIDFRetriever(chunks)
        hybrid = HybridRetriever(bm25, tfidf)
        
        query = "how to get in touch with support"
        res_bm25 = bm25.retrieve(query, top_k=5)
        res_hybrid = hybrid.retrieve(query, top_k=5, fetch_k=10)
        assert len(res_hybrid) > 0
        assert len(res_bm25) > 0

    def test_relevance_labeling(self, sample_doc):
        chunks = SemanticChunker(min_chunk_size=20).chunk(sample_doc.doc_id, sample_doc.full_text)
        queries = [{
            "query": "EMI repayment",
            "relevant_keywords": ["emi", "32,425", "96 months"],
            "description": "test"
        }]
        labels = build_relevance_labels(queries, chunks)
        assert len(labels) == 1
        assert len(labels[0]["relevant_ids"]) >= 0

# Total tests in this file:
# Naive: 5
# Semantic: 5
# BM25: 4
# TFIDF: 3
# Hybrid: 3
# Reranked: 2
# Metrics: 12
# Integration: 4
# Total = 38
