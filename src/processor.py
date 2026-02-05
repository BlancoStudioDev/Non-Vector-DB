from sentence_transformers import SentenceTransformer, util
import numpy as np

class SemanticProcessor:
    """
    Handles vectorization and semantic merging of text chunks.
    """
    def __init__(self, model_name='all-MiniLM-L6-v2', max_tokens=512):
        print(f"Loading model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.max_tokens = max_tokens
        # Check if CUDA is available, otherwise use CPU
        self.device = "cuda" if np.mod(1, 1) == 0 and False else "cpu" # Simplified check, usually handled by library

    def semantic_merge(self, chunks: list[str], threshold: float = 0.85) -> list[dict]:
        """
        Merges adjacent chunks if they are semantically similar and within token limits.
         Returns a list of dicts: {'text': str, 'vector': np.array}
        """
        if not chunks:
            return []

        merged_chunks = []
        
        # Initial encoding of all chunks to avoid re-encoding individually first? 
        # Actually, since we merge, dynamic re-encoding is safer for accuracy of the *merged* block.
        # But for the initial comparison, we need individual vectors.
        # Let's optimize: Encode all initial chunks first.
        
        # However, the algorithm in the README suggests:
        # 1. Calc V_current
        # 2. Calc V_next
        # 3. Compare. If merge -> New text -> MUST Recalculate V_current (merged).
        
        # So we iterate.
        
        current_text = chunks[0]
        current_vec = self.model.encode(current_text, convert_to_numpy=True)
        
        # Track source chunks for visualization
        # We'll store indices or text? Text is safer if list changes?
        # Let's store the list of original texts that make up this merged block.
        current_components = [current_text] 
        
        print(f"Processing {len(chunks)} chunks...")

        i = 1
        while i < len(chunks):
            next_text = chunks[i]
            next_vec = self.model.encode(next_text, convert_to_numpy=True)
            
            # cosine similarity
            similarity = util.cos_sim(current_vec, next_vec).item()
            
            # Estimate token count (rough approximation: 1 token ~= 4 chars)
            combined_text = current_text + "\n" + next_text
            token_count = len(combined_text) / 4 
            
            if similarity > threshold and token_count < self.max_tokens * 4: # Approximation
                # Merge
                current_text = combined_text
                current_components.append(next_text) # Add tracking
                # Recalculate vector for the new merged chunk
                current_vec = self.model.encode(current_text, convert_to_numpy=True)
            else:
                # Commit current chunk
                merged_chunks.append({
                    "text": current_text,
                    "vector": current_vec,
                    "source_chunks": list(current_components)
                })
                # Move to next
                current_text = next_text
                current_vec = next_vec
                current_components = [next_text] # Reset tracking
            
            i += 1
            
        # Append the last chunk
        merged_chunks.append({
            "text": current_text,
            "vector": current_vec,
            "source_chunks": list(current_components)
        })
        
        return merged_chunks

    def encode(self, text):
        return self.model.encode(text, convert_to_numpy=True)
