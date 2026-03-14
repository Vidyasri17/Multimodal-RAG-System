import fitz  # PyMuPDF
import os
import io
from PIL import Image
import tabula
import pandas as pd
from typing import List, Dict, Any

class DocumentParser:
    def __init__(self, output_dir: str = "src/ingestion/extracted"):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def parse_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        doc = fitz.open(pdf_path)
        filename = os.path.basename(pdf_path)
        extracted_content = []

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            
            # 1. Extract Text and Chunk it
            text = page.get_text()
            if text.strip():
                chunks = self.chunk_text(text)
                for i, chunk in enumerate(chunks):
                    extracted_content.append({
                        "type": "text",
                        "content": chunk,
                        "metadata": {
                            "source": filename,
                            "page": page_num + 1,
                            "chunk_id": i
                        }
                    })

            # 2. Extract Images
            image_list = page.get_images(full=True)
            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                
                image_name = f"{filename}_p{page_num + 1}_img{img_index}.{image_ext}"
                image_path = os.path.join(self.output_dir, image_name)
                
                with open(image_path, "wb") as f:
                    f.write(image_bytes)
                
                extracted_content.append({
                    "type": "image",
                    "content": image_path,
                    "metadata": {
                        "source": filename,
                        "page": page_num + 1,
                        "image_index": img_index
                    }
                })

            # 3. Extract Tables (using tabula)
            try:
                tables = tabula.read_pdf(pdf_path, pages=page_num + 1, multiple_tables=True)
                for table_index, table in enumerate(tables):
                    if not table.empty:
                        table_csv = table.to_csv(index=False)
                        extracted_content.append({
                            "type": "table",
                            "content": table_csv,
                            "metadata": {
                                "source": filename,
                                "page": page_num + 1,
                                "table_index": table_index
                            }
                        })
            except Exception as e:
                print(f"Error extracting table from page {page_num + 1}: {e}")

        doc.close()
        return extracted_content

    def parse_text(self, txt_path: str) -> List[Dict[str, Any]]:
        filename = os.path.basename(txt_path)
        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read()
        
        extracted_content = []
        chunks = self.chunk_text(text)
        for i, chunk in enumerate(chunks):
            extracted_content.append({
                "type": "text",
                "content": chunk,
                "metadata": {
                    "source": filename,
                    "page": 1,
                    "chunk_id": i
                }
            })
        return extracted_content

    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Simple sliding window chunking."""
        chunks = []
        if len(text) <= chunk_size:
            return [text]
        
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start += chunk_size - overlap
        return chunks

if __name__ == "__main__":
    # Test script
    parser = DocumentParser()
    # sample_pdf_path = "sample_documents/test.pdf"
    # content = parser.parse_pdf(sample_pdf_path)
    # print(content)
