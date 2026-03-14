from src.embeddings.model_loader import MultimodalEmbedder
from src.vector_store.chroma_manager import ChromaManager
from typing import List, Dict, Any

class MultimodalRetriever:
    def __init__(self):
        self.embedder = MultimodalEmbedder()
        self.chroma = ChromaManager()

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        # 1. Embed query (using text embedder)
        query_embedding = self.embedder.embed_text([query]).tolist()
        
        # 2. Query ChromaDB for a larger pool (e.g., top_k * 2)
        initial_top_k = top_k * 2
        results = self.chroma.query(query_embedding, n_results=initial_top_k)
        
        # 3. Process and Re-rank
        search_results = []
        if results['ids']:
            query_terms = query.lower().split()
            for i in range(len(results['ids'][0])):
                metadata = results['metadatas'][0][i]
                score = results['distances'][0][i]
                content = results['documents'][0][i] if results['documents'] else ""
                
                # Simple re-ranking: boost if query terms appear in content or ocr_text
                boost = 0
                for term in query_terms:
                    if term in content.lower():
                        boost += 0.1
                    if 'ocr_text' in metadata and term in metadata['ocr_text'].lower():
                        boost += 0.15
                
                # Adjust score (smaller is better for cosine distance)
                final_score = score - boost
                
                search_results.append({
                    "id": results['ids'][0][i],
                    "score": final_score,
                    "original_score": score,
                    "metadata": metadata,
                    "content": content
                })
        
        # Sort by boosted score
        search_results.sort(key=lambda x: x['score'])
        
        # Return top_k
        return search_results[:top_k]

if __name__ == "__main__":
    # Test script
    # retriever = MultimodalRetriever()
    # results = retriever.search("What is the sales data?")
    # print(results)
    pass
