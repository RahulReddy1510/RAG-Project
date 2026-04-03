import numpy as np
from typing import List, Dict, Any, Set

GROUND_TRUTH_QUERIES = [
    {
        "query": "What is the EMI amount and repayment tenure for the loan?",
        "relevant_keywords": ["2546", "96", "equated monthly", "8 years", "32,425", "60"],
        "description": "Financial repayment structure"
    },
    {
        "query": "What happens if the borrower defaults or fails to pay?",
        "relevant_keywords": ["default", "overdue", "penal interest", "24%", "SARFAESI", "tele calling", "legal action"],
        "description": "Default consequences"
    },
    {
        "query": "What is the rate of interest on the personal loan?",
        "relevant_keywords": ["13.65", "10.75", "interest rate", "p.a.", "per annum"],
        "description": "Interest rate details"
    },
    {
        "query": "What are the prepayment charges or foreclosure fees?",
        "relevant_keywords": ["prepayment", "2%", "outstanding", "ahead of", "repayment terms"],
        "description": "Prepayment conditions"
    },
    {
        "query": "What security or guarantee is required for the loan?",
        "relevant_keywords": ["guarantee", "security", "SK.VASU", "hypothecation", "unsecured", "property"],
        "description": "Collateral and security"
    },
    {
        "query": "How can the borrower contact customer service?",
        "relevant_keywords": ["1800 3000 1919", "response@dhfl.com", "customer", "9:30", "Monday"],
        "description": "Contact channels"
    },
    {
        "query": "What is the loan disbursement amount and how is it paid?",
        "relevant_keywords": ["192390", "1,500,000", "disbursal", "disbursement", "demand draft", "payee"],
        "description": "Disbursement process"
    },
    {
        "query": "What are the events that can trigger loan recall or default declaration?",
        "relevant_keywords": ["events of default", "outstanding", "forthwith", "insolvent", "resign", "bankrupt"],
        "description": "Default triggers"
    },
    {
        "query": "What fees and charges apply to the loan agreement?",
        "relevant_keywords": ["processing fee", "5,000", "tariff", "charges", "GST", "stamp duty", "Rs. 250"],
        "description": "Fee schedule"
    },
    {
        "query": "What are the conditions that must be met before loan disbursement?",
        "relevant_keywords": ["conditions", "disbursement", "documents", "sanction letter", "certificate of employment", "pre-condition"],
        "description": "Pre-disbursement requirements"
    }
]

def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    if not relevant_ids or k == 0: return 0.0
    top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    hits = sum(1 for cid in top_k if cid in relevant_set)
    return hits / k

def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    if not relevant_ids or k == 0: return 0.0
    top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    hits = sum(1 for cid in top_k if cid in relevant_set)
    return hits / len(relevant_set)

def reciprocal_rank(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    relevant_set = set(relevant_ids)
    for i, cid in enumerate(retrieved_ids):
        if cid in relevant_set:
            return 1.0 / (i + 1)
    return 0.0

def ndcg_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    relevant_set = set(relevant_ids)
    dcg = 0.0
    for i, cid in enumerate(retrieved_ids[:k]):
        if cid in relevant_set:
            dcg += 1.0 / np.log2(i + 2)
            
    idcg = 0.0
    for i in range(min(len(relevant_set), k)):
        idcg += 1.0 / np.log2(i + 2)
        
    return dcg / idcg if idcg > 0 else 0.0

def hit_rate_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    return 1.0 if any(cid in relevant_set for cid in top_k) else 0.0

def evaluate_query(query: str, retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> Dict[str, float]:
    return {
        "p_at_k": precision_at_k(retrieved_ids, relevant_ids, k),
        "r_at_k": recall_at_k(retrieved_ids, relevant_ids, k),
        "mrr": reciprocal_rank(retrieved_ids, relevant_ids),
        "ndcg_at_k": ndcg_at_k(retrieved_ids, relevant_ids, k),
        "hit_rate_at_k": hit_rate_at_k(retrieved_ids, relevant_ids, k)
    }

def aggregate_metrics(all_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    if not all_metrics: return {}
    agg = {}
    keys = all_metrics[0].keys()
    for k in keys:
        agg[k] = np.mean([m[k] for m in all_metrics])
    return agg

def build_relevance_labels(queries: List[Dict[str, Any]], chunks: List[Any]) -> List[Dict[str, Any]]:
    results = []
    for q_data in queries:
        query = q_data["query"]
        keywords = [k.lower() for k in q_data["relevant_keywords"]]
        relevant_ids = []
        
        for chunk in chunks:
            text_lower = chunk.text.lower()
            match_count = sum(1 for kw in keywords if kw in text_lower)
            if match_count >= 2:
                relevant_ids.append(chunk.chunk_id)
        
        results.append({
            "query": query,
            "relevant_ids": relevant_ids,
            "description": q_data.get("description", ""),
            "keyword_count": len(relevant_ids)
        })
    return results
