import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from src.extractor import DomScrubber
from src.processor import SemanticProcessor
from src.db import VectorDB
from src.retriever import Retriever

# Page Config
st.set_page_config(page_title="Semantic Chunking Viz", layout="wide")

@st.cache_resource
def load_models():
    """Load models once to avoid reloading on every interaction"""
    scrubber = DomScrubber()
    processor = SemanticProcessor()
    db = VectorDB("demo_db.sqlite") # We reuse the same DB file
    retriever = Retriever(db, processor)
    return scrubber, processor, db, retriever

scrubber, processor, db, retriever = load_models()

st.title("🧩 Semantic Block Splitting & Vector Clustering")

# Sidebar Statistics
st.sidebar.header("Processing Config")
similarity_threshold = st.sidebar.slider("Merge Threshold", 0.0, 1.0, 0.85, 0.05)
max_tokens = st.sidebar.number_input("Max Tokens per Chunk", 128, 2048, 512)
processor.max_tokens = max_tokens # Dynamically update config

st.sidebar.markdown("---")
st.sidebar.header("📊 Database Stats")
st.sidebar.metric("Total Documents", len(db.ids))

if st.sidebar.button("Reload Database"):
    st.cache_resource.clear()
    st.rerun()

# Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["1. Input & Scrubbing", "2. Semantic Merge", "3. Vector Space", "4. Search Demo", "5. Crawler", "6. Data Explorer"])

# Session state to hold processing results
if 'chunks' not in st.session_state:
    st.session_state.chunks = []
if 'merged_docs' not in st.session_state:
    st.session_state.merged_docs = []

with tab6:
    st.header("Database Content")
    st.write(f"Displaying {len(db.ids)} documents from `{db.db_path}`")
    
    if len(db.ids) > 0:
        # Create a DataFrame for easy viewing
        # We need to fetch details from DB because vectors/ids list doesn't have text
        # But wait, db.vectors is just vectors. db.ids is just IDs.
        # We need a method to get all docs or a slice.
        
        # Let's add a quick query to fetch recent docs
        try:
            cur = db.conn.cursor()
            cur.execute("SELECT id, text_content, parent_url, metadata FROM documents ORDER BY rowid DESC LIMIT 50")
            rows = cur.fetchall()
            
            data = []
            for r in rows:
                data.append({
                    "ID": r[0],
                    "Text": r[1][:100] + "...",
                    "URL": r[2],
                    "Metadata": r[3]
                })
            
            st.dataframe(pd.DataFrame(data))
        except Exception as e:
            st.error(f"Error reading DB: {e}")
    else:
        st.info("Database is empty.")

with tab1:
    st.header("Step 1: HTML Input & DOM Scrubbing")
    
    # Pre-fill with sample
    sample_html = """<!DOCTYPE html>
<html>
<head><title>AI Overview</title></head>
<body>
    <nav>Home | Contact</nav>
    <main>
        <h1>Artificial Intelligence</h1>
        <p>Artificial Intelligence (AI) is intelligence demonstrated by machines.</p>
        <div class="ad">Buy our AI toaster!</div>
        <p>Key goals include reasoning, representation, and learning.</p>
        
        <h2>Machine Learning</h2>
        <p>Machine Learning is a subset of AI.</p>
        <p>It creates models from data.</p>
    </main>
    <footer>Copyright 2024</footer>
</body>
</html>"""
    
    user_input = st.text_area("Paste HTML here:", sample_html, height=300)
    
    if st.button("Process Content"):
        with st.spinner("Scrubbing DOM..."):
            st.session_state.chunks = scrubber.get_text_blocks(user_input)
            
        with st.spinner("Merging Semantically..."):
            st.session_state.merged_docs = processor.semantic_merge(
                st.session_state.chunks, 
                threshold=similarity_threshold
            )
            
            # Re-index immediately for demo purposes
            # (In prod, we wouldn't clear DB every time, but here it helps visualization)
            # db.clear() # We don't have clear implemented, let's just add NEW ones.
            for doc in st.session_state.merged_docs:
                db.add_document(doc['text'], doc['vector'], "http://demo.local")
                
        st.success(f"Extracted {len(st.session_state.chunks)} raw chunks -> Merged into {len(st.session_state.merged_docs)} semantic blocks.")

    if st.session_state.chunks:
        st.subheader("Extracted Raw Chunks")
        st.write(st.session_state.chunks)

with tab2:
    st.header("Step 2: Semantic Merging")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Raw Blocks")
        for i, chunk in enumerate(st.session_state.chunks):
            st.text_area(f"Block {i}", chunk, height=100, disabled=True)
            
    with col2:
        st.subheader("Merged Semantic Documents")
        if st.session_state.merged_docs:
            for i, doc in enumerate(st.session_state.merged_docs):
                source_count = len(doc.get('source_chunks', []))
                label = "🧩 Merged" if source_count > 1 else "📄 Single"
                
                with st.expander(f"**Doc {i}** ({label} - {source_count} chunks)"):
                    st.markdown("**Final Text:**")
                    st.code(doc['text'])
                    
                    if source_count > 1:
                        st.markdown("**Composed of:**")
                        for j, source in enumerate(doc['source_chunks']):
                            st.text(f"Chunk {j+1}: {source[:80]}...")
        else:
            st.warning("Run processing in Tab 1 first.")

with tab3:
    st.header("Step 3: Vector Visualization (PCA)")
    
    # Use ALL vectors from the DB for a complete view
    # We need to ensure we have texts for them.
    # db.vectors are numpy arrays. We need to fetch text snippets.
    
    if len(db.vectors) > 1:
        st.info(f"Visualizing {len(db.vectors)} documents from Database.")
        
        vectors = db.vectors
        # Helper to get text snippets efficiently
        # We rely on db.ids and querying by ID or assuming order if not reloaded...
        # db.vectors and db.ids are append-only and sync in this simple impl.
        
        # We need texts for hover
        texts = []
        try:
            placeholders = ','.join(['?'] * len(db.ids))
            cur = db.conn.cursor()
            cur.execute("SELECT id, text_content FROM documents")
            id_map = {row[0]: row[1] for row in cur.fetchall()}
            
            texts = [id_map.get(doc_id, "Unknown")[:60] + "..." for doc_id in db.ids]
        except Exception:
            texts = ["Doc " + str(i) for i in range(len(vectors))]

        pca = PCA(n_components=2)
        vecs_2d = pca.fit_transform(vectors)
        
        df_plot = pd.DataFrame(vecs_2d, columns=['x', 'y'])
        df_plot['text'] = texts
        
        fig = px.scatter(df_plot, x='x', y='y', hover_data=['text'], text='text', title="Semantic Space (Entire Database)")
        fig.update_traces(textposition='top center')
        # Fix deprecation: use_container_width=True -> width=None (responsive) or just rely on Streamlit
        # St.plotly_chart(fig, use_container_width=True) -> width="stretch" is suggested by user, 
        # actually user log said: "replace use_container_width with width... For use_container_width=True, use width='stretch'"
        # Wait, 'width' argument in st.plotly_chart? Let's try to follow the log strictly or use standard Streamlit.
        # Streamlit st.plotly_chart usually takes use_container_width. Maybe the user has a very specific/new/old version?
        # User log: "Please replace `use_container_width` with `width` ... For `use_container_width=True`, use `width='stretch'`"
        # Okay, I will follow instructions.
        st.plotly_chart(fig, width="stretch") # Assuming this maps to what they want or simple removal if it fails? 
        # Let's hope the version supports 'width' param if it complains about use_container_width.
    else:
        st.warning("Not enough data in Database. Run Crawler (Tab 5) or Input content (Tab 1).")

with tab4:
    st.header("Step 4: Vector Retrieval & Re-ranking")
    
    query = st.text_input("Search Query:", "What is Machine Learning?")
    
    if st.button("Search"):
        # We search the DB directly, so we don't strictly need st.session_state.merged_docs to be populated
        # BUT the DB needs to have data.
        
        results = retriever.retrieve(query, top_k=5, final_k=3)
        if not results:
             st.warning("No results found. Index better content!")
        else:
            st.subheader("Top Results")
            for i, res in enumerate(results):
                with st.expander(f"Rank {i+1} (Score: {res['rerank_score']:.4f})  - {res.get('parent_url', 'local')}"):
                    st.write(res['text'])
                    st.caption(f"Source: {res.get('metadata', {}).get('title', 'Unknown')} | ID: {res['id']}")

with tab5:
    st.header("Step 5: Web Crawler")
    st.info("Crawl a website and add its content to the Vector Database.")
    
    crawl_url = st.text_input("Start URL:", "https://www.unimi.it")
    max_pages = st.slider("Max Pages to Crawl:", 1, 50, 5)
    
    if st.button("Start Crawling"):
        import requests
        from bs4 import BeautifulSoup
        from urllib.parse import urljoin, urlparse
        import time
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        log_area = st.empty()
        
        visited = set()
        queue = [crawl_url]
        pages_processed = 0
        base_domain = urlparse(crawl_url).netloc
        logs = []
        
        # Reset DB before starting new crawl
        db.clear()
        st.toast("Database cleared for new crawl session.")
        
        try:
            while queue and pages_processed < max_pages:
                current_url = queue.pop(0)
                if current_url in visited:
                    continue
                
                status_text.text(f"Processing ({pages_processed+1}/{max_pages}): {current_url}")
                
                try:
                    headers = {'User-Agent': 'Mozilla/5.0'}
                    response = requests.get(current_url, headers=headers, timeout=5)
                    
                    if response.status_code == 200:
                        soup = BeautifulSoup(response.text, 'html.parser')
                        
                        # Extract Links
                        for link in soup.find_all('a', href=True):
                            full_url = urljoin(current_url, link['href']).split('#')[0]
                            if urlparse(full_url).netloc == base_domain and full_url not in visited and full_url not in queue:
                                if not any(full_url.endswith(ext) for ext in ['.pdf', '.jpg', '.png']):
                                    queue.append(full_url)
                        
                        # Process Content
                        chunks = scrubber.get_text_blocks(response.text)
                        if chunks:
                            merged = processor.semantic_merge(chunks, threshold=similarity_threshold)
                            
                            # Update session state for Tab 2 visualization
                            # We extend the lists
                            st.session_state.chunks.extend(chunks)
                            st.session_state.merged_docs.extend(merged)
                            
                            for doc in merged:
                                db.add_document(
                                    doc['text'], 
                                    doc['vector'], 
                                    current_url, 
                                    metadata={"source": "crawler", "title": soup.title.string if soup.title else "No Title"}
                                )
                            logs.append(f"✅ {current_url} -> {len(merged)} docs added.")
                        else:
                            logs.append(f"⚠️ {current_url} -> No content.")
                        
                        pages_processed += 1
                        progress_bar.progress(pages_processed / max_pages)
                        visited.add(current_url)
                        time.sleep(0.5)
                        
                    else:
                         logs.append(f"❌ {current_url} -> Status {response.status_code}")
                         visited.add(current_url)

                except Exception as e:
                    logs.append(f"❌ Error {current_url}: {e}")
                    visited.add(current_url)
                
                log_area.text("\n".join(logs[-10:]))
                
            st.success("Crawling Complete! Database updated.")
            st.balloons()
            
        except Exception as e:
            st.error(f"Crawler failed: {e}")
