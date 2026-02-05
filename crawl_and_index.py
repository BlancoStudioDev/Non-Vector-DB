import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time
from src.extractor import DomScrubber
from src.processor import SemanticProcessor
from src.db import VectorDB

def is_valid_url(url, base_domain):
    parsed = urlparse(url)
    return bool(parsed.netloc) and (parsed.netloc == base_domain or parsed.netloc == "")

def crawl_and_index(start_url, max_pages=10, db_path="demo_db.sqlite"):
    # Setup
    print(f"🚀 Starting crawl of {start_url} (Max pages: {max_pages})")
    scrubber = DomScrubber()
    processor = SemanticProcessor()
    db = VectorDB(db_path)
    
    visited = set()
    queue = [start_url]
    pages_processed = 0
    
    base_domain = urlparse(start_url).netloc
    
    while queue and pages_processed < max_pages:
        current_url = queue.pop(0)
        
        if current_url in visited:
            continue
            
        print(f"[{pages_processed + 1}/{max_pages}] Processing: {current_url}")
        
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(current_url, headers=headers, timeout=10)
            if response.status_code != 200:
                print(f"Skipping {current_url}: Status {response.status_code}")
                visited.add(current_url)
                continue
            
            html_content = response.text
            
            # 1. Scrape Links (for next iteration)
            soup = BeautifulSoup(html_content, 'html.parser')
            for link in soup.find_all('a', href=True):
                full_url = urljoin(current_url, link['href'])
                # Cleaning url (remove fragments)
                full_url = full_url.split('#')[0]
                
                # Check domain strictness
                if urlparse(full_url).netloc == base_domain and full_url not in visited and full_url not in queue:
                    # Filter out non-html likely extensions
                    if not any(full_url.endswith(ext) for ext in ['.pdf', '.jpg', '.png', '.zip']):
                         queue.append(full_url)
            
            # 2. Extract & Process
            chunks = scrubber.get_text_blocks(html_content)
            
            if not chunks:
                print(f"No content found in {current_url}")
                visited.add(current_url)
                continue

            # 3. Semantic Merge
            merged_docs = processor.semantic_merge(chunks, threshold=0.82)
            
            # 4. Index
            print(f"  -> Found {len(chunks)} raw blocks, merged into {len(merged_docs)} docs.")
            for doc in merged_docs:
                db.add_document(
                    text=doc['text'],
                    vector=doc['vector'],
                    parent_url=current_url,
                    metadata={"source": "crawler", "title": soup.title.string if soup.title else "No Title"}
                )
                
            pages_processed += 1
            visited.add(current_url)
            
            # Be nice
            time.sleep(1)
            
        except Exception as e:
            print(f"Error processing {current_url}: {e}")
            visited.add(current_url)

    print("✅ Crawling complete.")

if __name__ == "__main__":
    crawl_and_index("https://www.unimi.it", max_pages=10)
