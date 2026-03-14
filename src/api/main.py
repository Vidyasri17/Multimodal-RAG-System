from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict, Any
import os
import shutil
from src.ingestion.document_parser import DocumentParser
from src.embeddings.model_loader import MultimodalEmbedder
from src.vector_store.chroma_manager import ChromaManager
from src.retrieval.retriever import MultimodalRetriever
from src.generation.generator import MultimodalGenerator
from dotenv import load_dotenv

from src.ingestion.image_processor import ImageProcessor

load_dotenv()

app = FastAPI(title="Multimodal RAG API")

@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Multimodal RAG System</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
        <style>
            :root {
                --primary: #6366f1;
                --secondary: #a855f7;
                --bg: #0f172a;
                --card-bg: #1e293b;
                --text: #f8fafc;
                --text-muted: #94a3b8;
            }
            body {
                font-family: 'Outfit', sans-serif;
                background-color: var(--bg);
                color: var(--text);
                margin: 0;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                min-height: 100vh;
                overflow-x: hidden;
            }
            .background-glow {
                position: fixed;
                top: 0;
                left: 0;
                width: 100vw;
                height: 100vh;
                background: radial-gradient(circle at 50% 50%, rgba(99, 102, 241, 0.1) 0%, transparent 50%);
                z-index: -1;
            }
            .container {
                max-width: 800px;
                padding: 40px;
                text-align: center;
                background: rgba(30, 41, 59, 0.7);
                backdrop-filter: blur(10px);
                border-radius: 24px;
                border: 1px solid rgba(255, 255, 255, 0.1);
                box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
                animation: fadeIn 0.8s ease-out;
            }
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            h1 {
                font-size: 3.5rem;
                font-weight: 600;
                margin-bottom: 1rem;
                background: linear-gradient(to right, var(--primary), var(--secondary));
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            p {
                font-size: 1.2rem;
                color: var(--text-muted);
                line-height: 1.6;
                margin-bottom: 2.5rem;
            }
            .features {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                margin-bottom: 3rem;
            }
            .feature-card {
                padding: 20px;
                background: rgba(255, 255, 255, 0.03);
                border-radius: 16px;
                border: 1px solid rgba(255, 255, 255, 0.05);
                transition: all 0.3s ease;
            }
            .feature-card:hover {
                transform: translateY(-5px);
                background: rgba(255, 255, 255, 0.05);
                border-color: var(--primary);
            }
            .feature-card h3 {
                margin: 0 0 10px 0;
                font-size: 1.1rem;
                color: var(--primary);
            }
            .feature-card p {
                font-size: 0.9rem;
                margin: 0;
            }
            .btn {
                display: inline-block;
                padding: 16px 32px;
                background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
                color: white;
                text-decoration: none;
                border-radius: 12px;
                font-weight: 600;
                font-size: 1.1rem;
                transition: all 0.3s ease;
                box-shadow: 0 10px 15px -3px rgba(99, 102, 241, 0.4);
            }
            .btn:hover {
                transform: scale(1.05);
                box-shadow: 0 20px 25px -5px rgba(99, 102, 241, 0.5);
            }
            .footer {
                margin-top: 2rem;
                font-size: 0.85rem;
                color: var(--text-muted);
            }
        </style>
    </head>
    <body>
        <div class="background-glow"></div>
        <div class="container">
            <h1>Multimodal RAG</h1>
            <p>Advanced Retrieval-Augmented Generation for Text, Tables, and Images. Synthesize complex documents into grounded intelligence.</p>
            
            <div class="features">
                <div class="feature-card">
                    <h3>Deep Ingestion</h3>
                    <p>PDF, OCR, and table structure preservation.</p>
                </div>
                <div class="feature-card">
                    <h3>CLIP Search</h3>
                    <p>Shared semantic space for cross-modal retrieval.</p>
                </div>
                <div class="feature-card">
                    <h3>Grounded VLM</h3>
                    <p>Visually aware reasoning using GPT-4o.</p>
                </div>
            </div>

            <a href="/docs" class="btn">Launch API Documentation</a>
            
            <div class="footer">
                Interface powered by FastAPI & Multimodal AI Pipeline
            </div>
        </div>
    </body>
    </html>
    """

# Initialize modules
parser = DocumentParser()
image_processor = ImageProcessor()
embedder = MultimodalEmbedder()
chroma_manager = ChromaManager()
retriever = MultimodalRetriever()
generator = None
try:
    generator = MultimodalGenerator()
except Exception as e:
    print(f"Warning: Generator initialization failed (likely missing API key): {e}")

class QueryRequest(BaseModel):
    query: str

class Source(BaseModel):
    document_id: str
    page_number: int
    content_type: str
    snippet: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]

@app.post("/ingest", status_code=201)
async def ingest_document(file: UploadFile = File(...)):
    # 1. Save file temporarily
    temp_path = f"tmp_{file.filename}"
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    try:
        content_items = []
        ext = os.path.splitext(file.filename)[1].lower()
        
        # 2. Parse based on file type
        if ext == ".pdf":
            content_items = parser.parse_pdf(temp_path)
        elif ext in [".txt", ".csv"]:
            content_items = parser.parse_text(temp_path)
        elif ext in [".png", ".jpg", ".jpeg"]:
            # Move standalone image to extracted dir for persistence
            image_name = f"standalone_{file.filename}"
            image_path = os.path.join(parser.output_dir, image_name)
            shutil.copy2(temp_path, image_path)
            
            content_items = [{
                "type": "image",
                "content": image_path,
                "metadata": {
                    "source": file.filename,
                    "page": 1
                }
            }]
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")
        
        # 3. Embed and Add to Vector Store
        for i, item in enumerate(content_items):
            type_flag = item["type"]
            metadata = item["metadata"]
            
            if type_flag == "text" or type_flag == "table":
                embedding = embedder.embed_text([item["content"]]).tolist()[0]
                chroma_manager.add_documents(
                    ids=[f"{file.filename}_{type_flag}_{i}"],
                    embeddings=[embedding],
                    metadatas=[{"type": type_flag, **metadata}],
                    documents=[item["content"]]
                )
            elif type_flag == "image":
                image_path = item["content"]
                
                # Perform OCR (Core Requirement)
                ocr_result = image_processor.extract_text_from_image(image_path)
                ocr_text = ocr_result["content"] if ocr_result["type"] == "image_ocr" else ""
                
                # Embed image visual features
                embedding = embedder.embed_images([image_path]).tolist()[0]
                chroma_manager.add_documents(
                    ids=[f"{file.filename}_{type_flag}_{i}"],
                    embeddings=[embedding],
                    metadatas=[{
                        "type": type_flag, 
                        "image_path": image_path, 
                        "ocr_text": ocr_text,
                        **metadata
                    }],
                    documents=[f"Image with text: {ocr_text}" if ocr_text else f"Image in {file.filename}"]
                )
        
        return {"message": f"Successfully ingested {file.filename} with {len(content_items)} items."}
    except Exception as e:
        print(f"Error during ingestion: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Only remove the temp file if it's NOT a PDF (PDF text/tables are already memory/db-stored)
        # For standalone images, we move them to extracted in the loop if they need to persist.
        # Actually, let's just make sure we moved standalone images.
        if os.path.exists(temp_path) and not temp_path.startswith("src/ingestion/extracted"):
             os.remove(temp_path)

@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    # 1. Retrieve relevant items
    search_results = retriever.search(request.query)
    
    # 2. Separate text and image context
    context_docs = []
    context_images = []
    sources = []
    
    for res in search_results:
        metadata = res['metadata']
        content_type = metadata['type']
        source_id = metadata['source']
        page = metadata['page']
        
        sources.append(Source(
            document_id=source_id,
            page_number=page,
            content_type=content_type,
            snippet=res['content'] if content_type != "image" else metadata['image_path']
        ))
        
        if content_type == "image":
            context_images.append({"path": metadata['image_path'], "metadata": metadata})
        else:
            context_docs.append({"content": res['content'], "metadata": metadata})

    # 3. Generate response using VLM
    if not generator:
         return QueryResponse(
            answer="Error: VLM generator not initialized. Please check API keys.",
            sources=sources
        )
        
    answer = generator.generate_response(request.query, context_docs, context_images)
    
    return QueryResponse(answer=answer, sources=sources)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
