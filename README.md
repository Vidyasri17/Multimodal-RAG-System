# Multimodal RAG System

This project is an advanced Retrieval-Augmented Generation (RAG) system capable of synthesizing information from complex, multimodal documents containing text, tables, and images.

## Features
- **Multimodal Ingestion**: Process PDFs and images to extract text, tables, and visual elements.
- **CLIP-based Embeddings**: Shared semantic space for cross-modal retrieval.
- **Visual Grounding**: Uses GPT-4o/V to generate answers that refer to specific visual evidence.
- **REST API**: FastAPI interface for document ingestion and querying.

## Setup

### Prerequisites
- Python 3.9+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on your system.
- Poppler (usually needed for some PDF libraries, though `PyMuPDF` is self-contained).
- Java (required for `tabula-py` table extraction).

### Installation
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set up environment variables:
   - Copy `.env.example` to `.env`.
   - Add your `OPENAI_API_KEY`.
   - (Optional) Add `TESSERACT_PATH` if Tesseract is not in your system PATH (e.g., `C:\Program Files\Tesseract-OCR\tesseract.exe`).

### Running the API
```bash
python -m src.api.main
```

## API Usage

### Endpoints

#### POST /ingest
Upload a PDF or image file for processing and indexing.
- **Body**: `multipart/form-data` with a `file` field.

#### POST /query
Submit a text query to get a multimodal answer.
- **Body**:
  ```json
  {
    "query": "What are the key trends in the visual chart?"
  }
  ```
- **Response**:
  ```json
  {
    "answer": "As seen in the bar chart (Image 1)...",
    "sources": [...]
  }
  ```

## Architecture
See [ARCHITECTURE.md](ARCHITECTURE.md) for a detailed breakdown of the system design.
