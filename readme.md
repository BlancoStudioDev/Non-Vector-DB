Technical Design: Semantic Block Splitting & Vector Clustering

L'obiettivo è superare i limiti del naive chunking implementando una segmentazione basata sulla struttura DOM e un raffinamento tramite Vector Similarity Merge.
1. Fase di Estrazione e Pulizia (DOM Scrubbing)

Invece di processare l'intero HTML, il parser deve isolare il contenuto core per ridurre il rumore vettoriale.

    Targeting: Selezione del tag <main> o, in assenza, del div con la più alta Text-to-HTML ratio.

    Pruning: Rimozione ricorsiva di nav, footer, header, script, style e aside.

    Flat Extraction: Estrazione dei nodi <div> di primo livello (o sezioni semantiche) all'interno del container principale.

2. Pipeline di Processing Semantico

Per ogni pagina, l'algoritmo non deve limitarsi a salvare i nodi estratti, ma deve eseguire un Linear Semantic Merge.
Algoritmo di Merge (Pseudo-codice)

Sia L=[d1​,d2​,...,dn​] la lista dei blocchi di testo estratti da una pagina.

    Vettorizzazione Iniziale: Calcola l'embedding Vi​ per ogni blocco di​.

    Iterazione di Confronto:

        Calcola la Cosine Similarity tra blocchi adiacenti:
        S=∥Vi​∥∥Vi+1​∥Vi​⋅Vi+1​​

        Merge Threshold (T): Se S>T (valore consigliato: 0.82 - 0.88), i blocchi vengono fusi:

            dnew​=di​+"\n"+di+1​

            Ricalcola Vnew​ per il blocco fuso.

        Constraint di Lunghezza: Se il merge supera il max_token_limit del modello di embedding (es. 512 o 1024 token), interrompi il merge forzatamente per evitare troncamenti.

3. Architettura del Database Vettoriale

Il DB deve supportare una struttura a Multi-Vector Document.

    Schema del Record:

        uuid: Chiave primaria.

        parent_url: Indice per recuperare tutti i frammenti della stessa pagina.

        content_hash: Per evitare duplicati in caso di crawling multiplo.

        vector: Embedding del blocco (Float32).

        metadata: { "is_merged": bool, "dom_path": string, "priority": int }.

4. Strategia di Retrieval (RAG Optimized)

La ricerca avviene in due step per garantire precisione su ~250k vettori:

    Stage 1 (ANN Search): Utilizzo di Cosine Similarity su indice HNSW per recuperare i top-K (es. top 50) candidati.

    Stage 2 (Re-ranking): Passaggio dei 50 candidati a un modello Cross-Encoder. Il Cross-Encoder analizza la coppia (Query, Chunk) e assegna un punteggio di rilevanza reale, eliminando i falsi positivi della similarità vettoriale semplice.

Esempio Implementation (Python/PyTorch-like)
Python

def semantic_merge(chunks, model, threshold=0.85):
    merged_chunks = []
    if not chunks: return []
    
    current_text = chunks[0]
    current_vec = model.encode(current_text)
    
    for i in range(1, len(chunks)):
        next_vec = model.encode(chunks[i])
        similarity = cosine_similarity(current_vec, next_vec)
        
        if similarity > threshold:
            # Merge semantico
            current_text += "\n" + chunks[i]
            current_vec = model.encode(current_text) # Re-embedding del blocco fuso
        else:
            merged_chunks.append({"text": current_text, "vec": current_vec})
            current_text = chunks[i]
            current_vec = next_vec
            
    merged_chunks.append({"text": current_text, "vec": current_vec})
    return merged_chunks