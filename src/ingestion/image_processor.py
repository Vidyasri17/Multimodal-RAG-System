import os
import pytesseract
from PIL import Image
from typing import Dict, Any

class ImageProcessor:
    def __init__(self, tesseract_cmd: str = None):
        tesseract_cmd = tesseract_cmd or os.getenv("TESSERACT_PATH")
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def extract_text_from_image(self, image_path: str) -> Dict[str, Any]:
        """Performs OCR on an image and returns the text."""
        try:
            image = Image.open(image_path)
            # Pre-processing could be added here
            text = pytesseract.image_to_string(image)
            return {
                "type": "image_ocr",
                "content": text.strip(),
                "metadata": {
                    "source": os.path.basename(image_path),
                    "original_image_path": image_path
                }
            }
        except Exception as e:
            print(f"Error performing OCR on {image_path}: {e}")
            return {
                "type": "image_ocr_error",
                "content": str(e),
                "metadata": {
                    "source": os.path.basename(image_path),
                    "original_image_path": image_path
                }
            }

if __name__ == "__main__":
    # Test script
    # processor = ImageProcessor()
    # print(processor.extract_text_from_image("sample_documents/test.png"))
    pass
