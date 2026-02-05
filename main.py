import os
import time
from src.extractor import DomScrubber
from src.processor import SemanticProcessor
from src.db import VectorDB
from src.retriever import Retriever

def main():
    # Sample HTML Content (simulated webpage)
    sample_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Artificial Intelligence Overview</title>
        <script>console.log('tracker');</script>
    </head>
    <body>
        <nav>Menu: Home | About | Contact</nav>
        <header><h1>The Future of AI</h1></header>
        
        <main>
            <div class="content">
                <p>Artificial Intelligence (AI) is intelligence demonstrated by machines, as opposed to the natural intelligence displayed by humans or animals.</p>
                
                <div class="ad">Buy our AI toaster!</div>
                
                <p>Leading AI textbooks define the field as the study of "intelligent agents": any device that perceives its environment and takes actions that maximize its chance of successfully achieving its goals.</p>
            </div>
            
            <section class="details">
                <h2>History of AI</h2>
                <p>The field was founded on the assumption that human intelligence "can be so precisely described that a machine can be made to simulate it".</p>
                <p>This raised philosophical arguments about the mind and the ethics of creating artificial beings endowed with human-like intelligence.</p>
            </section>
            
            <div class="sidebar">
                <p>Related links: Machine Learning, Deep Learning.</p>
            </div>
        </main>
        
        <footer>Copyright 2024 AI Corp</footer>
    </body>
    </html>
    """
    
    # 1. Setup
    print("Initializing pipeline...")
    scrubber = DomScrubber()
    processor = SemanticProcessor() # Downloads model if needed
    db = VectorDB("demo_db.sqlite")
    retriever = Retriever(db, processor)
    
    # 2. Extract & Process
    print("\n--- Step 1: DOM Scrubbing & Extraction ---")
    chunks = scrubber.get_text_blocks(sample_html)
    print(f"Extracted {len(chunks)} raw blocks:")
    for c in chunks:
        print(f" - {c[:50]}...")

    # 3. Semantic Merge
    print("\n--- Step 2: Semantic Merge ---")
    merged_docs = processor.semantic_merge(chunks, threshold=0.1) 
    # NOTE: Low threshold for demo because sample chunks are few and distinct.
    # In real world, threshold is higher (0.8+).
    
    print(f"Merged into {len(merged_docs)} semantic documents.")
    for d in merged_docs:
        print(f" [V] {d['text'][:60].replace(chr(10), ' ')}... (Size: {len(d['text'])})")
        
    # 4. Storage
    print("\n--- Step 3: Indexing ---")
    for doc in merged_docs:
        db.add_document(
            text=doc['text'],
            vector=doc['vector'],
            parent_url="http://example.com/ai-article",
            metadata={"source": "demo"}
        )
    print("Indexing complete.")
    
    # 5. Retrieval
    query = "What are the ethical concerns of AI?"
    print(f"\n--- Step 4: Retrieval (Query: '{query}') ---")
    
    results = retriever.retrieve(query, top_k=5, final_k=3)
    
    print("\nTop Results:")
    for i, res in enumerate(results):
        print(f"{i+1}. Score: {res['rerank_score']:.4f} | Text: {res['text'][:100]}...")

if __name__ == "__main__":
    main()
