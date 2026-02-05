import sqlite3
import numpy as np
import uuid
import json
import os

class VectorDB:
    """
    A local vector database using SQLite for metadata and NumPy for vector storage.
    Note: For production, use FAISS, Qdrant, Pinecone, etc.
    This is a pedagogical implementation.
    """
    
    def __init__(self, db_path="local_vector_db.sqlite"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.vectors = [] # In-memory vector cache for brute-force search
        self.ids = []     # Corresponding IDs for vectors
        self._init_db()

    def clear(self):
        """Resets the database."""
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM documents")
        self.conn.commit()
        self.vectors = []
        self.ids = []

    def _init_db(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                parent_url TEXT,
                content_hash TEXT,
                text_content TEXT,
                metadata TEXT
            )
        ''')
        self.conn.commit()
        # Load existing vectors if we were persisting them purely in SQL, 
        # but here we might just reset or handle simple ephemeral vector state for the demo.
        # For this demo, we'll just append. If restarting, we'd need to re-load.
        # Let's clean slate for simplicity or load? 
        # Let's assume ephemeral vectors for this session or rudimentary persistence could be added.
        # To make it slightly robust, let's say we won't reload vectors from disk in this simple version
        # unless we stored them as blobs in sqlite. Let's store them as blobs in sqlite to be safe.
        
        try:
             cursor.execute('ALTER TABLE documents ADD COLUMN vector_blob BLOB')
        except sqlite3.OperationalError:
            pass # Column likely exists

        # Reload vectors
        cursor.execute('SELECT id, vector_blob FROM documents')
        rows = cursor.fetchall()
        for r in rows:
            if r[1]:
                vec = np.frombuffer(r[1], dtype=np.float32)
                self.ids.append(r[0])
                self.vectors.append(vec)

    def add_document(self, text: str, vector: np.ndarray, parent_url: str, content_hash: str = "", metadata: dict = None):
        doc_id = str(uuid.uuid4())
        meta_json = json.dumps(metadata if metadata else {})
        vector_blob = vector.astype(np.float32).tobytes()
        
        cursor = self.conn.cursor()
        cursor.execute('''
            INSERT INTO documents (id, parent_url, content_hash, text_content, metadata, vector_blob)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (doc_id, parent_url, content_hash, text, meta_json, vector_blob))
        
        self.conn.commit()
        
        self.ids.append(doc_id)
        self.vectors.append(vector)
        
        return doc_id

    def search(self, query_vector: np.ndarray, top_k: int = 5):
        """
        Performs exact nearest neighbor search (Cosine Similarity).
        """
        if not self.vectors:
            return []

        # Stack vectors: (N, D)
        all_vecs = np.stack(self.vectors)
        
        # Normalize for cosine similarity: dot product of normalized vectors
        # Assuming query_vector is already normalized or we normalize both?
        # Standard cosine similarity: A . B / (|A|*|B|)
        
        norm_vecs = np.linalg.norm(all_vecs, axis=1, keepdims=True)
        norm_query = np.linalg.norm(query_vector)
        
        if norm_query == 0:
            return []

        # Avoid division by zero
        norm_vecs[norm_vecs == 0] = 1e-10
        
        # (N, D) . (D,) -> (N,)
        scores = np.dot(all_vecs, query_vector) / (norm_vecs.flatten() * norm_query)
        
        # Get top K indices
        # argsort gives ascending, so we take last k and reverse
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        results = []
        cursor = self.conn.cursor()
        
        for idx in top_indices:
            doc_id = self.ids[idx]
            score = scores[idx]
            
            cursor.execute('SELECT text_content, metadata, parent_url FROM documents WHERE id = ?', (doc_id,))
            row = cursor.fetchone()
            if row:
                results.append({
                    "id": doc_id,
                    "score": float(score),
                    "text": row[0],
                    "metadata": json.loads(row[1]),
                    "parent_url": row[2]
                })
                
        return results
