import re
from bs4 import BeautifulSoup, NavigableString, Comment

class DomScrubber:
    """
    Cleaner for HTML content to extract core text for vectorization.
    """

    EXCLUDED_TAGS = ['script', 'style', 'noscript', 'meta', 'head', 'link', 'svg', 'path', 'symbol']
    EXCLUDED_TAGS = ['script', 'style', 'noscript', 'meta', 'head', 'link', 'svg', 'path', 'symbol']
    NOISE_TAGS = ['nav', 'footer', 'header', 'aside', 'form', 'iframe', 'ads', 'promo']
    SEMANTIC_TOKENS = ['card', 'paragraph--', 'box', 'item', 'article', 'section-content', 'views-row']

    def __init__(self, min_length=20):
        self.min_length = min_length

    def clean_html(self, html_content: str) -> BeautifulSoup:
        """
        Parses HTML and removes structural noise (scripts, styles, headers, etc.).
        """
        soup = BeautifulSoup(html_content, 'html.parser')

        # Remove specialized noise tags
        for tag in soup(self.EXCLUDED_TAGS + self.NOISE_TAGS):
            tag.decompose()
        
        # Remove comments
        for comment in soup.find_all(text=lambda text: isinstance(text, Comment)):
            comment.extract()

        return soup

    def extract_main_content(self, soup: BeautifulSoup):
        """
        Identifies the core content container.
        1. Tries to find <main>
        2. Falls back to finding the <div> or <article> with highest text density.
        """
        main_tag = soup.find('main')
        if main_tag:
            return main_tag
        
        # Heuristic fallback: Find the container with the most text content
        candidates = soup.find_all(['div', 'article', 'section'])
        best_candidate = None
        max_text_len = 0

        for tag in candidates:
            # Quick text extraction without recursion overhead for score
            text_len = len(tag.get_text(strip=True))
            if text_len > max_text_len:
                max_text_len = text_len
                best_candidate = tag
        
        return best_candidate if best_candidate else soup.body if soup.body else soup

    def get_text_blocks(self, html_content: str):
        """
        Returns a list of text blocks using a hierarchical strategy.
        - Headers (h1-h6) start a new chunk.
        - 'Atomic' containers (div/section without internal headers) are treated as single blocks.
        """
        soup = self.clean_html(html_content)
        core_node = self.extract_main_content(soup)

        if not core_node:
            return []

        chunks = []
        current_chunk_parts = []
        
        def flush():
            if current_chunk_parts:
                text = "\n".join(current_chunk_parts).strip()
                if len(text) > self.min_length:
                    chunks.append(text)
                current_chunk_parts.clear()

        def traverse(node):
            # 1. Text Node
            if isinstance(node, NavigableString):
                text = node.strip()
                if text:
                    current_chunk_parts.append(text)
                return

            # 2. Header -> Hard Split
            if node.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                flush()
                # The header text becomes the start of the new chunk
                header_text = node.get_text(separator=" ", strip=True)
                current_chunk_parts.append(f"## {header_text}") # Markdown style for context
                return # Don't recurse into header children, we got the text

            # 3. Block Elements / Containers with Semantic Classes
            # We look for specific class names that indicate a self-contained content block (e.g. cards, cms paragraphs)
            is_semantic_block = False
            if node.name == 'div' and node.has_attr('class'):
                classes = node.get('class', [])
            # 3. Block Elements / Containers with Semantic Classes
            # We look for specific class names that indicate a self-contained content block (e.g. cards, cms paragraphs)
            is_semantic_block = False
            if node.name == 'div' and node.has_attr('class'):
                classes = node.get('class', [])
                # Check if any class contains our tokens
                if any(any(token in cls for token in self.SEMANTIC_TOKENS) for cls in classes):
                    is_semantic_block = True
            
            # 4. Standard Block Elements
            is_block = node.name in ['div', 'section', 'article', 'li', 'blockquote', 'td'] or is_semantic_block
            
            if is_block:
                # Check for headers inside this block (to decide if we recurse or treat as atomic)
                has_headers = node.find(['h1', 'h2', 'h3', 'h4', 'h5', 'h6'])
                
                # Check for NESTED semantic blocks. 
                # If this block contains other cards/paragraphs, we MUST recurse to split them.
                has_nested_semantic = False
                
                # Check descendants (efficiently, stop at first match)
                # We do this check if we are considering atomic strategy (i.e. no headers) 
                # OR if it is a semantic block (to split nested ones).
                
                should_check_nested = (not has_headers) or is_semantic_block
                
                if should_check_nested:
                    for descendant in node.descendants:
                        if descendant.name == 'div' and descendant.has_attr('class'):
                             child_classes = descendant.get('class', [])
                             if any(any(token in cls for token in self.SEMANTIC_TOKENS) for cls in child_classes):
                                 has_nested_semantic = True
                                 break

                has_major_header = node.find(['h1', 'h2', 'h3'])
                
                # Logic Refined:
                # Treat as Atomic IF:
                # 1. No Headers AND No Nested Semantic Blocks
                # 2. Is Semantic Block AND No Major Headers (h1-h3) AND No Nested Semantic Blocks
                
                is_atomic_candidate = (not has_headers) or (is_semantic_block and not has_major_header)
                
                if is_atomic_candidate and not has_nested_semantic:
                    # Atomic Block strategy
                    flush() 
                    
                    # Special handling: Preserve some structure in text?
                    # For now, separators.
                    block_text = node.get_text(separator="\n", strip=True)
                    
                    # Clean up: remove excessive newlines
                    block_text = "\n".join([line.strip() for line in block_text.splitlines() if line.strip()])
                    
                    if len(block_text) > self.min_length:
                        # Add metadata hint if possible? For now just text.
                        # Maybe prefix with a marker?
                        chunks.append(block_text)
                    return # Do not recurse
                
                # If it HAS headers (and isn't a simple card), it's a wrapper. Recurse.

            # Recurse for general containers (ul, or divs with headers)
            for child in node.children:
                traverse(child)

        traverse(core_node)
        flush() # Final flush
        
        # Post-processing: Deduplicate
        unique_chunks = list(dict.fromkeys(chunks))
        return unique_chunks
