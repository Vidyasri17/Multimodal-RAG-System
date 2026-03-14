from sentence_transformers import SentenceTransformer
from PIL import Image
import torch
import os
from typing import List, Union

class MultimodalEmbedder:
    def __init__(self, model_name: str = "clip-ViT-B-32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)

    def embed_text(self, text: List[str]) -> torch.Tensor:
        """Generates embeddings for a list of text strings."""
        return self.model.encode(text, convert_to_tensor=True)

    def embed_images(self, image_paths: List[str]) -> torch.Tensor:
        """Generates embeddings for a list of image paths."""
        images = [Image.open(path) for path in image_paths]
        return self.model.encode(images, convert_to_tensor=True)

if __name__ == "__main__":
    # Test script
    # embedder = MultimodalEmbedder()
    # print(embedder.embed_text(["Hello, world!"]).shape)
    pass
