import os
import base64
from typing import List, Dict, Any, Union
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class MultimodalGenerator:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is not set.")
        self.client = OpenAI(api_key=self.api_key)

    def _encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def generate_response(self, query: str, context_documents: List[Dict[str, Any]], context_images: List[Dict[str, Any]]) -> str:
        # 1. Construct prompt
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant that answers queries based on the provided text context and images. "
                           "Your responses must be visually grounded. Please refer to specific visual elements as 'As shown in the image on page X...' or 'As seen in Image 1'. "
                           "Be accurate and mention which source you are deriving information from. "
                           "If an image has OCR text provided, use it to supplement your visual understanding."
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"User Query: {query}\n\nRelevant Context:\n"}
                ]
            }
        ]

        # 2. Add text context
        for doc in context_documents:
            messages[1]["content"].append({
                "type": "text", 
                "text": f"Source: {doc['metadata'].get('source', 'Unknown')}, Page: {doc['metadata'].get('page', 'Unknown')}\n"
                        f"Content: {doc['content']}\n"
            })

        # 3. Add images
        for i, img_ctx in enumerate(context_images):
            img_path = img_ctx['path']
            ocr_text = img_ctx['metadata'].get('ocr_text', '')
            base64_image = self._encode_image(img_path)
            
            messages[1]["content"].append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
            })
            
            image_ref_text = f"Reference: This image is labeled as 'Image {i+1}' and comes from {os.path.basename(img_path)}."
            if ocr_text:
                image_ref_text += f" Detected text in image via OCR: {ocr_text}"
            
            messages[1]["content"].append({
                "type": "text",
                "text": image_ref_text
            })

        # 4. Generate
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                max_tokens=1000
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error during VLM generation: {e}")
            return f"Error: Unable to generate response with VLM. {e}"

if __name__ == "__main__":
    # Test script (requires API key)
    # generator = MultimodalGenerator()
    # response = generator.generate_response("What's in this chart?", [{"content": "...", "metadata": {"source": "test.pdf", "page": 1}}], ["path/to/img.png"])
    # print(response)
    pass
