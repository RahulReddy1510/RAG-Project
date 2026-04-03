import re
import numpy as np
from typing import List, Tuple, Dict, Any
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from chunking import Chunk

def tokenize(text: str) -> List[str]:
    """Lowercase and extract alphanumeric tokens."""
    return re.findall(r'\b[a-zA-Z0-9]+\b', text.lower())

def get_bigrams(tokens: List[str]) -> List[str]:
    """Extract bigrams from tokens."""
    return [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens)-1)]

class BM25Retriever:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.corpus = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus)

    def retrieve(self, query: str, top_k: 5) -> List[Tuple[Chunk, float]]:
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in top_indices]

class TFIDFRetriever:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1,2), 
            max_df=0.85, 
            sublinear_tf=True,
            tokenizer=tokenize,
            token_pattern=None
        )
        self.chunk_texts = [c.text for c in chunks]
        self.matrix = self.vectorizer.fit_transform(self.chunk_texts)

    def retrieve(self, query: str, top_k: 5) -> List[Tuple[Chunk, float]]:
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.matrix).flatten()
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [(self.chunks[i], float(similarities[i])) for i in top_indices]

class HybridRetriever:
    def __init__(self, bm25_retriever: BM25Retriever, tfidf_retriever: TFIDFRetriever, k: int = 60):
        self.bm25 = bm25_retriever
        self.tfidf = tfidf_retriever
        self.k = k

    def retrieve(self, query: str, top_k: 5, fetch_k: 20) -> List[Tuple[Chunk, float]]:
        bm25_res = self.bm25.retrieve(query, top_k=fetch_k)
        tfidf_res = self.tfidf.retrieve(query, top_k=fetch_k)
        
        scores: Dict[str, float] = {}
        chunk_map: Dict[str, Chunk] = {}
        
        # Apply RRF: score(d) = Σ 1/(k + rank(d))
        for rank, (chunk, _) in enumerate(bm25_res):
            chunk_map[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0) + 1.0 / (self.k + rank)
            
        for rank, (chunk, _) in enumerate(tfidf_res):
            chunk_map[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0) + 1.0 / (self.k + rank)
            
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return [(chunk_map[cid], scores[cid]) for cid in sorted_ids[:top_k]]

class RerankedHybridRetriever:
    def __init__(self, hybrid_retriever: HybridRetriever):
        self.hybrid = hybrid_retriever

    def retrieve(self, query: str, top_k: 5, fetch_k: 20) -> List[Tuple[Chunk, float]]:
        initial_res = self.hybrid.retrieve(query, top_k=fetch_k, fetch_k=fetch_k)
        
        query_tokens = tokenize(query)
        query_bigrams = get_bigrams(query_tokens)
        
        reranked = []
        for chunk, base_score in initial_res:
            chunk_tokens = tokenize(chunk.text)
            chunk_bigrams = get_bigrams(chunk_tokens)
            
            # 1. Term Coverage (0.4)
            term_coverage = len(set(query_tokens) & set(chunk_tokens)) / max(len(set(query_tokens)), 1)
            
            # 2. Bigram Coverage (0.3)
            bigram_coverage = len(set(query_bigrams) & set(chunk_bigrams)) / max(len(set(query_bigrams)), 1)
            
            # 3. Heading Bonus (0.15)
            heading_bonus = 0.0
            if chunk.section:
                section_tokens = tokenize(chunk.section)
                if any(t in section_tokens for t in query_tokens):
                    heading_bonus = 0.15
            
            # 4. Early Bonus (0.05) - query terms in first 20% of tokens
            early_bonus = 0.0
            cutoff = int(len(chunk_tokens) * 0.2)
            if cutoff > 0:
                first_tokens = set(chunk_tokens[:cutoff])
                if any(t in first_tokens for t in query_tokens):
                    early_bonus = 0.05
            
            # Composite Score
            # RRF scores are small, TF-IDF scores are [0,1], BM25 is potentially large.
            # Hybrid (RRF) scores are usually in range [0.016, 0.033] for 2 retrievers.
            # Normalizing base_score for weights might be tricky, but let's stick to the specs.
            # Specs: 0.4*term + 0.3*bigram + 0.2*base + 0.15*heading + 0.05*early
            final_score = (0.4 * term_coverage) + (0.3 * bigram_coverage) + \
                          (0.2 * base_score) + heading_bonus + early_bonus
            
            reranked.append((chunk, final_score))
            
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked[:top_k]
