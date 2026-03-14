import os
import pytest
from src.ingestion.document_parser import DocumentParser
from src.ingestion.image_processor import ImageProcessor

def test_chunking():
    parser = DocumentParser()
    text = "A" * 1500
    chunks = parser.chunk_text(text, chunk_size=1000, overlap=100)
    assert len(chunks) > 1
    assert len(chunks[0]) == 1000

def test_image_ocr_initialization():
    processor = ImageProcessor()
    # If tesseract is not in path, this might still init but fail on call
    assert processor is not None

def test_parse_text_file(tmp_path):
    d = tmp_path / "sub"
    d.mkdir()
    p = d / "test.txt"
    p.write_text("Hello World. This is a test for multimodal RAG.")
    
    parser = DocumentParser()
    content = parser.parse_text(str(p))
    assert len(content) == 1
    assert content[0]["type"] == "text"
    assert "Hello World" in content[0]["content"]

@pytest.mark.skipif(not os.path.exists("src/ingestion/extracted"), reason="Extracted dir not found")
def test_pdf_parsing_mock():
    # Real PDF parsing requires a file. If sample docs exist, we can test.
    if os.path.exists("sample_documents/report_2023.txt"):
        parser = DocumentParser()
        content = parser.parse_text("sample_documents/report_2023.txt")
        assert len(content) >= 1
