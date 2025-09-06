from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import os
import uuid
import aiofiles
from typing import Optional, Dict, Any
import logging
from datetime import datetime
# Removed magic import - not needed
from pathlib import Path
import asyncio
from contextlib import asynccontextmanager

# Pydantic models for request/response
from pydantic import BaseModel, Field
from enum import Enum
# Import our PDF processing service
from .core.services.pdf_processor import PDFProcessor, PDFProcessingError, DocumentStructure

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
class Config:
    UPLOAD_DIR = "uploads"
    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
    ALLOWED_EXTENSIONS = {".pdf"}
    SUPPORTED_LANGUAGES = ["en", "es", "fr", "de", "it", "pt", "ru", "zh", "ja", "ko"]

config = Config()

# Pydantic models
class TranslationLanguage(str, Enum):
    ENGLISH = "en"
    SPANISH = "es"
    FRENCH = "fr"
    GERMAN = "de"
    ITALIAN = "it"
    PORTUGUESE = "pt"
    RUSSIAN = "ru"
    CHINESE = "zh"
    JAPANESE = "ja"
    KOREAN = "ko"

class UploadRequest(BaseModel):
    source_language: TranslationLanguage = Field(..., description="Source language of the PDF")
    target_language: TranslationLanguage = Field(..., description="Target language for translation")
    document_name: Optional[str] = Field(None, description="Custom document name")

class UploadResponse(BaseModel):
    document_id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Original filename")
    file_size: int = Field(..., description="File size in bytes")
    status: str = Field(..., description="Upload status")
    upload_timestamp: datetime = Field(..., description="Upload timestamp")
    source_language: str = Field(..., description="Source language")
    target_language: str = Field(..., description="Target language")
    estimated_processing_time: Optional[str] = Field(None, description="Estimated processing time")

class DocumentStatus(BaseModel):
    document_id: str
    status: str
    progress: float = Field(..., ge=0.0, le=1.0, description="Processing progress (0.0 to 1.0)")
    current_chapter: Optional[int] = None
    total_chapters: Optional[int] = None
    chapters_completed: int = 0
    total_paragraphs: Optional[int] = None
    paragraphs_processed: int = 0
    current_step: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    error_message: Optional[str] = None
    document_structure: Optional[Dict[str, Any]] = None

# Global document storage (In production, use database)
documents_db: Dict[str, Dict[str, Any]] = {}

# Initialize PDF processor
pdf_processor = PDFProcessor()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    # Startup
    logger.info("Starting PDF Translation Service...")
    
    # Create upload directory
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    
    # Initialize any background services here
    logger.info("Service initialized successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down PDF Translation Service...")

# Initialize FastAPI app
app = FastAPI(
    title="AI PDF Translation Service",
    description="AI-powered PDF translation service with paragraph-level processing",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Utility functions
async def validate_pdf_file(file: UploadFile) -> tuple[bool, str]:
    """Validate uploaded PDF file"""
    
    # Check file extension
    if not file.filename.lower().endswith('.pdf'):
        return False, "File must be a PDF"
    
    # Check file size
    file_size = 0
    content = await file.read()
    file_size = len(content)
    
    # Reset file pointer
    await file.seek(0)
    
    if file_size > config.MAX_FILE_SIZE:
        return False, f"File size exceeds maximum limit of {config.MAX_FILE_SIZE // (1024*1024)}MB"
    
    if file_size == 0:
        return False, "File is empty"
    
    # Check PDF file header instead of using magic
    try:
        # PDF files start with %PDF- version number
        if not content.startswith(b'%PDF-'):
            return False, "Invalid file type. Expected PDF file"
    except Exception as e:
        logger.warning(f"Could not validate PDF header: {e}")
        # Continue with extension-based validation
    
    return True, "Valid PDF file"

async def save_uploaded_file(file: UploadFile, document_id: str) -> str:
    """Save uploaded file to disk"""
    file_extension = Path(file.filename).suffix
    filename = f"{document_id}{file_extension}"
    file_path = os.path.join(config.UPLOAD_DIR, filename)
    
    try:
        async with aiofiles.open(file_path, 'wb') as f:
            content = await file.read()
            await f.write(content)
        
        logger.info(f"File saved: {file_path}")
        return file_path
    except Exception as e:
        logger.error(f"Error saving file: {e}")
        raise HTTPException(status_code=500, detail="Failed to save uploaded file")

def estimate_processing_time(file_size: int) -> str:
    """Estimate processing time based on file size"""
    # Rough estimation: 1MB = 30 seconds processing time
    estimated_minutes = (file_size / (1024 * 1024)) * 0.5
    
    if estimated_minutes < 1:
        return "Less than 1 minute"
    elif estimated_minutes < 60:
        return f"Approximately {int(estimated_minutes)} minutes"
    else:
        hours = int(estimated_minutes // 60)
        minutes = int(estimated_minutes % 60)
        return f"Approximately {hours}h {minutes}m"

async def process_pdf_document(document_id: str, file_path: str, source_lang: str, target_lang: str):
    """Background task to process PDF document"""
    try:
        # Update status to analyzing
        documents_db[document_id]["status"] = "analyzing"
        documents_db[document_id]["current_step"] = "Analyzing PDF structure"
        documents_db[document_id]["progress"] = 0.1
        documents_db[document_id]["updated_at"] = datetime.now()
        
        logger.info(f"Starting PDF analysis for document {document_id}")
        
        # Step 1: Process PDF with our PDF processor service
        document_structure: DocumentStructure = await pdf_processor.process_document(
            file_path, document_id
        )
        
        # Step 2: Update document record with structure information
        documents_db[document_id]["status"] = "structuring"
        documents_db[document_id]["current_step"] = "Extracting document structure"
        documents_db[document_id]["progress"] = 0.3
        documents_db[document_id]["total_chapters"] = len(document_structure.chapters)
        documents_db[document_id]["total_paragraphs"] = document_structure.total_paragraphs
        documents_db[document_id]["document_type"] = document_structure.document_type.value
        documents_db[document_id]["word_count"] = document_structure.total_word_count
        documents_db[document_id]["estimated_processing_time"] = f"{document_structure.estimated_processing_time:.1f} minutes"
        documents_db[document_id]["updated_at"] = datetime.now()
        
        # Store the document structure for later use
        documents_db[document_id]["document_structure"] = {
            "title": document_structure.title,
            "author": document_structure.author,
            "total_pages": document_structure.total_pages,
            "document_type": document_structure.document_type.value,
            "chapters": [
                {
                    "id": chapter.id,
                    "chapter_number": chapter.chapter_number,
                    "title": chapter.title,
                    "start_page": chapter.start_page,
                    "end_page": chapter.end_page,
                    "word_count": chapter.word_count,
                    "paragraph_count": len(chapter.paragraphs),
                    "estimated_translation_time": chapter.estimated_translation_time
                }
                for chapter in document_structure.chapters
            ]
        }
        
        logger.info(
            f"PDF structure extracted for {document_id}: "
            f"{len(document_structure.chapters)} chapters, "
            f"{document_structure.total_paragraphs} paragraphs, "
            f"{document_structure.total_word_count} words"
        )
        
        # Step 3: Start translation processing
        documents_db[document_id]["status"] = "translating" 
        documents_db[document_id]["current_step"] = "Starting translation process"
        documents_db[document_id]["progress"] = 0.4
        documents_db[document_id]["updated_at"] = datetime.now()
        
        # TODO: Here you would integrate with the translation service
        # For now, simulate translation progress
        total_paragraphs = document_structure.total_paragraphs
        for i, chapter in enumerate(document_structure.chapters, 1):
            documents_db[document_id]["current_chapter"] = i
            documents_db[document_id]["current_step"] = f"Translating chapter {i}: {chapter.title}"
            
            # Simulate paragraph-by-paragraph translation
            for j, paragraph in enumerate(chapter.paragraphs, 1):
                # Simulate translation delay
                await asyncio.sleep(0.1)  # Remove in production
                
                # Update progress
                total_processed = sum(
                    len(documents_db[document_id]["document_structure"]["chapters"][k].get("paragraphs", []))
                    for k in range(i-1)
                ) + j
                
                progress = 0.4 + (0.5 * total_processed / total_paragraphs)
                documents_db[document_id]["progress"] = min(progress, 0.9)
                documents_db[document_id]["paragraphs_processed"] = total_processed
                documents_db[document_id]["updated_at"] = datetime.now()
            
            # Mark chapter as completed
            documents_db[document_id]["chapters_completed"] = i
            documents_db[document_id]["updated_at"] = datetime.now()
            
            logger.info(f"Completed translating chapter {i} of document {document_id}")
        
        # Step 4: Generate exports (CSV files)
        documents_db[document_id]["status"] = "exporting"
        documents_db[document_id]["current_step"] = "Generating CSV exports"
        documents_db[document_id]["progress"] = 0.95
        documents_db[document_id]["updated_at"] = datetime.now()
        
        # TODO: Implement CSV export generation
        await asyncio.sleep(1)  # Simulate export generation
        
        # Final completion
        documents_db[document_id]["status"] = "completed"
        documents_db[document_id]["current_step"] = "Processing completed"
        documents_db[document_id]["progress"] = 1.0
        documents_db[document_id]["updated_at"] = datetime.now()
        
        logger.info(f"Document {document_id} processing completed successfully")
        
    except PDFProcessingError as e:
        logger.error(f"PDF processing error for document {document_id}: {e}")
        documents_db[document_id]["status"] = "error"
        documents_db[document_id]["error_message"] = f"PDF processing failed: {str(e)}"
        documents_db[document_id]["current_step"] = "Error occurred"
        documents_db[document_id]["updated_at"] = datetime.now()
    except Exception as e:
        logger.error(f"Unexpected error processing document {document_id}: {e}")
        documents_db[document_id]["status"] = "error"
        documents_db[document_id]["error_message"] = f"Processing failed: {str(e)}"
        documents_db[document_id]["current_step"] = "Error occurred"
        documents_db[document_id]["updated_at"] = datetime.now()
        documents_db[document_id]["progress"] = 0.1
        
        logger.info(f"Document {document_id} processing completed successfully")
        
        # Update final status
        documents_db[document_id]["status"] = "completed"
        documents_db[document_id]["progress"] = 1.0
        documents_db[document_id]["updated_at"] = datetime.now()
        
    except Exception as e:
        logger.error(f"Error processing document {document_id}: {e}")
        documents_db[document_id]["status"] = "error"
        documents_db[document_id]["error_message"] = str(e)
        documents_db[document_id]["updated_at"] = datetime.now()

# API Routes
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "service": "AI PDF Translation Service",
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": datetime.now()
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "uptime": "running",
        "upload_dir_exists": os.path.exists(config.UPLOAD_DIR),
        "active_documents": len(documents_db),
        "timestamp": datetime.now()
    }

@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF file to translate"),
    source_language: TranslationLanguage = TranslationLanguage.ENGLISH,
    target_language: TranslationLanguage = TranslationLanguage.SPANISH,
    document_name: Optional[str] = None
):
    """
    Upload a PDF file for translation
    
    - **file**: PDF file to be translated
    - **source_language**: Source language of the document
    - **target_language**: Target language for translation
    - **document_name**: Optional custom name for the document
    """
    
    try:
        # Validate source and target languages are different
        if source_language == target_language:
            raise HTTPException(
                status_code=400, 
                detail="Source and target languages must be different"
            )
        
        # Validate PDF file
        is_valid, validation_message = await validate_pdf_file(file)
        if not is_valid:
            raise HTTPException(status_code=400, detail=validation_message)
        
        # Generate unique document ID
        document_id = str(uuid.uuid4())
        
        # Get file size
        content = await file.read()
        file_size = len(content)
        await file.seek(0)  # Reset file pointer
        
        # Save file
        file_path = await save_uploaded_file(file, document_id)
        
        # Create document record
        document_record = {
            "document_id": document_id,
            "filename": file.filename,
            "original_filename": file.filename,
            "document_name": document_name or file.filename,
            "file_path": file_path,
            "file_size": file_size,
            "source_language": source_language.value,
            "target_language": target_language.value,
            "status": "uploaded",
            "progress": 0.0,
            "created_at": datetime.now(),
            "updated_at": datetime.now(),
            "total_chapters": None,
            "current_chapter": None,
            "chapters_completed": 0,
            "error_message": None
        }
        
        # Store in database
        documents_db[document_id] = document_record
        
        # Start background processing
        background_tasks.add_task(
            process_pdf_document,
            document_id,
            file_path,
            source_language.value,
            target_language.value
        )
        
        logger.info(f"Document {document_id} uploaded successfully: {file.filename}")
        
        # Prepare response
        response = UploadResponse(
            document_id=document_id,
            filename=file.filename,
            file_size=file_size,
            status="uploaded",
            upload_timestamp=document_record["created_at"],
            source_language=source_language.value,
            target_language=target_language.value,
            estimated_processing_time=estimate_processing_time(file_size)
        )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error during upload: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during upload")

@app.get("/documents/{document_id}/status", response_model=DocumentStatus)
async def get_document_status(document_id: str):
    """Get processing status of a document"""
    
    if document_id not in documents_db:
        raise HTTPException(status_code=404, detail="Document not found")
    
    doc = documents_db[document_id]
    
    return DocumentStatus(
        document_id=document_id,
        status=doc["status"],
        progress=doc["progress"],
        current_chapter=doc.get("current_chapter"),
        total_chapters=doc.get("total_chapters"),
        chapters_completed=doc["chapters_completed"],
        created_at=doc["created_at"],
        updated_at=doc["updated_at"],
        error_message=doc.get("error_message")
    )

@app.get("/documents")
async def list_documents():
    """List all documents with their status"""
    
    documents = []
    for doc_id, doc_data in documents_db.items():
        documents.append({
            "document_id": doc_id,
            "filename": doc_data["filename"],
            "status": doc_data["status"],
            "progress": doc_data["progress"],
            "created_at": doc_data["created_at"],
            "source_language": doc_data["source_language"],
            "target_language": doc_data["target_language"]
        })
    
    return {
        "documents": documents,
        "total_count": len(documents)
    }

@app.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """Delete a document and its associated files"""
    
    if document_id not in documents_db:
        raise HTTPException(status_code=404, detail="Document not found")
    
    try:
        # Get document info
        doc = documents_db[document_id]
        
        # Delete file from disk
        if os.path.exists(doc["file_path"]):
            os.remove(doc["file_path"])
            logger.info(f"Deleted file: {doc['file_path']}")
        
        # Remove from database
        del documents_db[document_id]
        
        logger.info(f"Document {document_id} deleted successfully")
        
        return {"message": "Document deleted successfully", "document_id": document_id}
        
    except Exception as e:
        logger.error(f"Error deleting document {document_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete document")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Remove in production
        log_level="info"
    )
