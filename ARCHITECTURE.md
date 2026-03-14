# Multimodal RAG System Architecture

## Overview
The Multimodal RAG System is designed to handle complex documents containing text, tables, and images. It utilizes a decoupled pipeline for data ingestion, embedding, indexing, retrieval, and generation.

## Components

### 1. Ingestion Pipeline
- **Document Parser**: Extracts text, tables, and images from PDF and text documents. Implements sliding-window chunking for long text.
- **Image Processor**: Performs OCR (via Tesseract) on standalone images and images extracted from PDFs to provide textual context for visual elements.

### 2. Embedding & Indexing
- **Multimodal Embedding Model**: Uses `clip-ViT-B-32` to map text and images into a shared semantic space, enabling cross-modal retrieval.
- **Vector Database**: ChromaDB stores CLIP embeddings. Metadata includes `ocr_text` for images, `source`, `page`, and `content_type`.

### 3. Retrieval System
- **Cross-Modal Retriever**: Executes vector similarity search across all document types.
- **Re-ranking Logic**: Implements a keyword-based boost strategy. Results are re-scored if query terms appear in the `ocr_text` of images or the content of text/tables, ensuring strong textual matches are prioritized alongside semantic ones.

### 4. Generation System
- **Vision-Language Model (VLM)**: Integrates with `GPT-4o` via OpenAI API.
- **Visual Grounding**: The generator receives both raw image data (base64) and retrieved text. It uses the `ocr_text` to enhance understanding of charts and diagrams, generating answers that explicitly cite sources (e.g., "Image 1 from report.pdf").

### 5. API Layer
- **FastAPI**: Provides `/ingest` for document processing and `/query` for RAG-based question answering.

## Data Flow
1. User uploads a document (PDF, TXT, PNG, etc.).
2. The pipeline decomposes the document into chunks: text, tables, and images.
3. Images are processed via OCR to extract embedded text.
4. Each chunk is embedded using CLIP and stored in ChromaDB with metadata.
5. User sends a text query to `/query`.
6. The retriever performs a vector search, then re-ranks results based on keyword relevance in text and image OCR.
7. The VLM receives the top results (text snippets + images) and generates a grounded response.
8. The final JSON response includes the answer and a list of sources for transparency.
