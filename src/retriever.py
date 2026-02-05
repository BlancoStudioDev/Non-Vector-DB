from sentence_transformers import CrossEncoder
import numpy as np
from .db import VectorDB
from .processor import SemanticProcessor

class Retriever:
    """
    Two-stage retriever:
    1. ANN/Cosine Similarity (via VectorDB)
    2. Cross-Encoder Re-ranking
    """
    
    def __init__(self, db: VectorDB, processor: SemanticProcessor, reranker_model='cross-encoder/ms-marco-MiniLM-L-6-v2'):
        self.db = db
        self.processor = processor # reused for encoding query
        print(f"Loading CrossEncoder: {reranker_model}...")
        self.reranker = CrossEncoder(reranker_model)

    def retrieve(self, query: str, top_k: int = 50, final_k: int = 5):
        """
        Executes the retrieval pipeline.
        """
        # Stage 1: Retrieve candidates
        print(f"Stage 1: Retrieving top {top_k} candidates for query: '{query}'")
        query_vec = self.processor.encode(query)
        candidates = self.db.search(query_vec, top_k=top_k)
        
        if not candidates:
            return []

        # Stage 2: Re-rank
        print(f"Stage 2: Re-ranking {len(candidates)} candidates...")
        
        # Prepare pairs for cross-encoder
        pairs = [[query, doc['text']] for doc in candidates]
        
        # Predict scores
        scores = self.reranker.predict(pairs)
        
        # Combine scores with docs
        ranked_results = []
        for i, score in enumerate(scores):
            candidates[i]['rerank_score'] = float(score)
            ranked_results.append(candidates[i])
            
        # Sort by re-rank score descending
        ranked_results.sort(key=lambda x: x['rerank_score'], reverse=True)
        
        return ranked_results[:final_k]
