import chromadb
from chromadb.config import Settings
import os
from typing import List, Dict, Any

class ChromaManager:
    def __init__(self, persist_directory: str = "src/vector_store/chroma"):
        self.persist_directory = persist_directory
        if not os.path.exists(self.persist_directory):
            os.makedirs(self.persist_directory)
            
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name="multimodal_rag",
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, ids: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]], documents: List[str] = None):
        """Adds embeddings and metadata to the collection."""
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )

    def query(self, query_embeddings: List[List[float]], n_results: int = 5) -> List[Dict[str, Any]]:
        """Queries the collection using embeddings."""
        return self.collection.query(
            query_embeddings=query_embeddings,
            n_results=n_results
        )

if __name__ == "__main__":
    # Test script
    # manager = ChromaManager()
    # manager.add_documents(["id1"], [[0.1, 0.2, 0.3]], [{"source": "test", "type": "text"}], ["This is a test document."])
    # results = manager.query([[0.1, 0.2, 0.3]])
    # print(results)
    pass
