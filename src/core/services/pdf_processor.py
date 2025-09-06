"""
PDF Processing Service

This service handles the extraction and analysis of PDF documents,
including structure detection, chapter identification, and paragraph extraction.
"""

import asyncio
import logging
import os
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

import PyPDF2
import pdfplumber
from pdfplumber.page import Page
# import magic  # Removed due to Windows compatibility issues

logger = logging.getLogger(__name__)


class DocumentType(Enum):
    """Types of document structures detected"""
    SIMPLE_TEXT = "simple_text"
    ACADEMIC_PAPER = "academic_paper"
    BOOK_CHAPTERS = "book_chapters"
    TECHNICAL_MANUAL = "technical_manual"
    UNKNOWN = "unknown"


class ProcessingStatus(Enum):
    """PDF processing status states"""
    PENDING = "pending"
    ANALYZING = "analyzing"
    EXTRACTING = "extracting"
    STRUCTURING = "structuring"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class Paragraph:
    """Represents a paragraph in the document"""
    id: str
    sequence_number: int
    text: str
    page_number: int
    position: Dict[str, float]  # x, y coordinates
    font_size: Optional[float] = None
    font_name: Optional[str] = None
    is_header: bool = False
    is_footer: bool = False
    word_count: int = field(init=False)
    char_count: int = field(init=False)
    
    def __post_init__(self):
        self.word_count = len(self.text.split())
        self.char_count = len(self.text)


@dataclass
class Chapter:
    """Represents a chapter in the document"""
    id: str
    chapter_number: int
    title: str
    start_page: int
    end_page: int
    paragraphs: List[Paragraph] = field(default_factory=list)
    word_count: int = field(init=False)
    estimated_translation_time: float = field(init=False)
    
    def __post_init__(self):
        self.word_count = sum(p.word_count for p in self.paragraphs)
        # Rough estimate: 500 words per minute for translation
        self.estimated_translation_time = max(self.word_count / 500, 0.5)


@dataclass
class DocumentStructure:
    """Represents the complete document structure"""
    document_id: str
    filename: str
    title: Optional[str]
    author: Optional[str]
    total_pages: int
    document_type: DocumentType
    chapters: List[Chapter] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    processing_status: ProcessingStatus = ProcessingStatus.PENDING
    created_at: datetime = field(default_factory=datetime.now)
    
    @property
    def total_paragraphs(self) -> int:
        return sum(len(chapter.paragraphs) for chapter in self.chapters)
    
    @property
    def total_word_count(self) -> int:
        return sum(chapter.word_count for chapter in self.chapters)
    
    @property
    def estimated_processing_time(self) -> float:
        """Estimate total processing time in minutes"""
        return sum(chapter.estimated_translation_time for chapter in self.chapters)


class PDFProcessingError(Exception):
    """Custom exception for PDF processing errors"""
    pass


class PDFProcessor:
    """
    Main PDF processing service that handles document analysis,
    structure detection, and content extraction.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._get_default_config()
        self.logger = logging.getLogger(__name__)
        
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration for PDF processing"""
        return {
            "min_paragraph_length": 20,  # Minimum characters for a paragraph
            "max_paragraph_length": 2000,  # Maximum characters for a paragraph
            "chapter_detection_patterns": [
                r"^Chapter\s+\d+",
                r"^\d+\.\s+[A-Z]",
                r"^[A-Z]{2,}\s+\d+",
                r"^Section\s+\d+",
            ],
            "header_footer_threshold": 0.1,  # 10% from top/bottom of page
            "min_font_size": 8,
            "max_font_size": 72,
            "ignore_patterns": [
                r"^Page\s+\d+",
                r"^\d+$",  # Just numbers
                r"^Copyright",
                r"^©",
            ]
        }
    
    async def process_document(self, file_path: str, document_id: str) -> DocumentStructure:
        """
        Main method to process a PDF document
        
        Args:
            file_path: Path to the PDF file
            document_id: Unique identifier for the document
            
        Returns:
            DocumentStructure with extracted content and metadata
        """
        try:
            self.logger.info(f"Starting PDF processing for document {document_id}")
            
            # Step 1: Validate file
            await self._validate_pdf_file(file_path)
            
            # Step 2: Extract basic metadata
            metadata = await self._extract_metadata(file_path)
            
            # Step 3: Analyze document structure
            document_type = await self._analyze_document_type(file_path)
            
            # Step 4: Extract content with structure
            chapters = await self._extract_chapters_and_paragraphs(file_path, document_type)
            
            # Step 5: Create document structure
            filename = Path(file_path).name
            document_structure = DocumentStructure(
                document_id=document_id,
                filename=filename,
                title=metadata.get('title'),
                author=metadata.get('author'),
                total_pages=metadata.get('pages', 0),
                document_type=document_type,
                chapters=chapters,
                metadata=metadata,
                processing_status=ProcessingStatus.COMPLETED
            )
            
            self.logger.info(
                f"PDF processing completed for {document_id}: "
                f"{len(chapters)} chapters, {document_structure.total_paragraphs} paragraphs"
            )
            
            return document_structure
            
        except Exception as e:
            self.logger.error(f"Error processing PDF {document_id}: {str(e)}")
            raise PDFProcessingError(f"Failed to process PDF: {str(e)}") from e

    async def _validate_pdf_file(self, file_path: str) -> None:
        """Validate that the file is a proper PDF"""
        if not os.path.exists(file_path):
            raise PDFProcessingError(f"File not found: {file_path}")

        # Check file size
        file_size = os.path.getsize(file_path)
        if file_size == 0:
            raise PDFProcessingError("PDF file is empty")

        # Check MIME type (disabled for Windows compatibility)
        try:
            # You could use `python-magic` here if available
            pass
        except Exception as e:
            self.logger.warning(f"Could not verify MIME type: {e}")

        # Try reading PDF with PyPDF2
        try:
            with open(file_path, "rb") as file:
                pdf_reader = PyPDF2.PdfReader(file)
                if not hasattr(pdf_reader, "pages") or len(pdf_reader.pages) == 0:
                    raise PDFProcessingError("PDF has no pages")
        except Exception as e:
            raise PDFProcessingError(f"Cannot read PDF file: {str(e)}")
    
    async def _extract_metadata(self, file_path: str) -> Dict[str, Any]:
        """Extract metadata from PDF"""
        metadata = {}
        
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                # Basic info
                metadata['pages'] = len(pdf_reader.pages)
                
                # Document info
                if pdf_reader.metadata:
                    doc_info = pdf_reader.metadata
                    metadata['title'] = doc_info.get('/Title', '').strip()
                    metadata['author'] = doc_info.get('/Author', '').strip()
                    metadata['subject'] = doc_info.get('/Subject', '').strip()
                    metadata['creator'] = doc_info.get('/Creator', '').strip()
                    metadata['producer'] = doc_info.get('/Producer', '').strip()
                    
                    # Creation date
                    if '/CreationDate' in doc_info:
                        metadata['creation_date'] = doc_info['/CreationDate']
                
                # File info
                metadata['file_size'] = os.path.getsize(file_path)
                metadata['encrypted'] = pdf_reader.is_encrypted
                
        except Exception as e:
            self.logger.warning(f"Could not extract all metadata: {e}")
            metadata['pages'] = 0
        
        return metadata
    
    async def _analyze_document_type(self, file_path: str) -> DocumentType:
        """Analyze document to determine its type and structure"""
        try:
            with pdfplumber.open(file_path) as pdf:
                # Sample first few pages for analysis
                sample_text = ""
                max_pages = min(5, len(pdf.pages))
                
                for i in range(max_pages):
                    page_text = pdf.pages[i].extract_text() or ""
                    sample_text += page_text + "\n"
                
                # Detect patterns
                if self._has_chapter_patterns(sample_text):
                    return DocumentType.BOOK_CHAPTERS
                elif self._has_academic_patterns(sample_text):
                    return DocumentType.ACADEMIC_PAPER
                elif self._has_manual_patterns(sample_text):
                    return DocumentType.TECHNICAL_MANUAL
                else:
                    return DocumentType.SIMPLE_TEXT
                    
        except Exception as e:
            self.logger.warning(f"Could not analyze document type: {e}")
            return DocumentType.UNKNOWN
    
    def _has_chapter_patterns(self, text: str) -> bool:
        """Check if text contains chapter patterns"""
        patterns = self.config['chapter_detection_patterns']
        for pattern in patterns:
            if re.search(pattern, text, re.MULTILINE | re.IGNORECASE):
                return True
        return False
    
    def _has_academic_patterns(self, text: str) -> bool:
        """Check if text contains academic paper patterns"""
        academic_keywords = ['abstract', 'introduction', 'methodology', 'results', 'conclusion', 'references']
        text_lower = text.lower()
        return sum(keyword in text_lower for keyword in academic_keywords) >= 3
    
    def _has_manual_patterns(self, text: str) -> bool:
        """Check if text contains technical manual patterns"""
        manual_keywords = ['installation', 'configuration', 'troubleshooting', 'appendix', 'specifications']
        text_lower = text.lower()
        return sum(keyword in text_lower for keyword in manual_keywords) >= 2
    
    async def _extract_chapters_and_paragraphs(self, file_path: str, document_type: DocumentType) -> List[Chapter]:
        """Extract chapters and paragraphs from PDF"""
        chapters = []
        
        try:
            with pdfplumber.open(file_path) as pdf:
                current_chapter = None
                paragraph_counter = 0
                
                for page_num, page in enumerate(pdf.pages, 1):
                    # Extract text with position information
                    text_elements = self._extract_text_elements(page)
                    
                    for element in text_elements:
                        # Skip headers, footers, and noise
                        if self._should_skip_element(element, page):
                            continue
                        
                        # Check if this starts a new chapter
                        if self._is_chapter_start(element['text'], document_type):
                            # Save previous chapter
                            if current_chapter:
                                chapters.append(current_chapter)
                            
                            # Start new chapter
                            chapter_title = self._extract_chapter_title(element['text'])
                            chapter_number = len(chapters) + 1
                            
                            current_chapter = Chapter(
                                id=f"chapter_{chapter_number}",
                                chapter_number=chapter_number,
                                title=chapter_title,
                                start_page=page_num,
                                end_page=page_num,
                                paragraphs=[]
                            )
                        
                        # Create paragraph
                        if current_chapter is None:
                            # Create default chapter for documents without clear chapter structure
                            current_chapter = Chapter(
                                id="chapter_1",
                                chapter_number=1,
                                title="Document Content",
                                start_page=1,
                                end_page=page_num,
                                paragraphs=[]
                            )
                        
                        # Add paragraph to current chapter
                        if self._is_valid_paragraph(element['text']):
                            paragraph_counter += 1
                            paragraph = Paragraph(
                                id=f"para_{paragraph_counter}",
                                sequence_number=paragraph_counter,
                                text=element['text'].strip(),
                                page_number=page_num,
                                position=element['position'],
                                font_size=element.get('font_size'),
                                font_name=element.get('font_name')
                            )
                            current_chapter.paragraphs.append(paragraph)
                            current_chapter.end_page = page_num
                
                # Add the last chapter
                if current_chapter and current_chapter.paragraphs:
                    chapters.append(current_chapter)
                
                # Ensure we have at least one chapter
                if not chapters:
                    chapters.append(Chapter(
                        id="chapter_1",
                        chapter_number=1,
                        title="Document Content",
                        start_page=1,
                        end_page=len(pdf.pages),
                        paragraphs=[]
                    ))
                
        except Exception as e:
            self.logger.error(f"Error extracting chapters and paragraphs: {e}")
            raise PDFProcessingError(f"Failed to extract content: {str(e)}")
        
        return chapters
    
    def _extract_text_elements(self, page: Page) -> List[Dict[str, Any]]:
        """Extract text elements with position and formatting info"""
        elements = []
        
        try:
            # Extract text with character-level details
            chars = page.chars
            
            if not chars:
                # Fallback to simple text extraction
                text = page.extract_text()
                if text:
                    elements.append({
                        'text': text,
                        'position': {'x': 0, 'y': 0},
                        'font_size': None,
                        'font_name': None
                    })
                return elements
            
            # Group characters into text blocks
            current_text = ""
            current_position = None
            current_font = None
            
            for char in chars:
                if char.get('text', '').strip():
                    current_text += char['text']
                    if current_position is None:
                        current_position = {'x': char['x0'], 'y': char['top']}
                        current_font = {
                            'size': char.get('size'),
                            'name': char.get('fontname')
                        }
                elif current_text.strip():
                    # End of text block
                    elements.append({
                        'text': current_text.strip(),
                        'position': current_position,
                        'font_size': current_font['size'],
                        'font_name': current_font['name']
                    })
                    current_text = ""
                    current_position = None
                    current_font = None
            
            # Add final text block if exists
            if current_text.strip():
                elements.append({
                    'text': current_text.strip(),
                    'position': current_position,
                    'font_size': current_font['size'] if current_font else None,
                    'font_name': current_font['name'] if current_font else None
                })
                
        except Exception as e:
            self.logger.warning(f"Error extracting text elements: {e}")
            # Fallback to simple text extraction
            text = page.extract_text()
            if text:
                elements.append({
                    'text': text,
                    'position': {'x': 0, 'y': 0},
                    'font_size': None,
                    'font_name': None
                })
        
        return elements
    
    def _should_skip_element(self, element: Dict[str, Any], page: Page) -> bool:
        """Determine if a text element should be skipped"""
        text = element['text'].strip()
        
        # Skip empty text
        if not text:
            return True
        
        # Skip very short text (likely noise)
        if len(text) < 3:
            return True
        
        # Check against ignore patterns
        for pattern in self.config['ignore_patterns']:
            if re.match(pattern, text, re.IGNORECASE):
                return True
        
        # Skip headers and footers based on position
        position = element['position']
        if position:
            page_height = page.height
            y_position = position['y']
            
            # Header (top 10% of page)
            if y_position > page_height * (1 - self.config['header_footer_threshold']):
                return True
            
            # Footer (bottom 10% of page)
            if y_position < page_height * self.config['header_footer_threshold']:
                return True
        
        return False
    
    def _is_chapter_start(self, text: str, document_type: DocumentType) -> bool:
        """Check if text indicates the start of a new chapter"""
        if document_type == DocumentType.SIMPLE_TEXT:
            return False
        
        # Check chapter patterns
        for pattern in self.config['chapter_detection_patterns']:
            if re.match(pattern, text.strip(), re.IGNORECASE):
                return True
        
        return False
    
    def _extract_chapter_title(self, text: str) -> str:
        """Extract chapter title from chapter header text"""
        # Remove chapter numbering and clean up
        title = re.sub(r'^(Chapter\s+\d+[\.\:]?\s*)', '', text, flags=re.IGNORECASE)
        title = re.sub(r'^\d+[\.\:\s]+', '', title)
        return title.strip()
    
    def _is_valid_paragraph(self, text: str) -> bool:
        """Check if text qualifies as a valid paragraph"""
        text = text.strip()
        
        # Check length requirements
        if len(text) < self.config['min_paragraph_length']:
            return False
        
        if len(text) > self.config['max_paragraph_length']:
            return False
        
        # Should contain actual sentences (not just numbers or symbols)
        word_count = len(text.split())
        if word_count < 3:
            return False
        
        return True
    
    async def get_processing_progress(self, document_id: str) -> Dict[str, Any]:
        """Get processing progress for a document (placeholder for now)"""
        # In a real implementation, this would check a database or cache
        # For now, return a sample progress
        return {
            "document_id": document_id,
            "status": "processing",
            "progress": 0.5,
            "current_step": "extracting_paragraphs",
            "estimated_completion": "2 minutes"
        }
    
    def get_supported_formats(self) -> List[str]:
        """Get list of supported file formats"""
        return [".pdf"]
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        return {
            "supported_formats": self.get_supported_formats(),
            "max_file_size": "50MB",
            "average_processing_time": "2-5 minutes per document",
            "supported_languages": "50+ languages via LLM APIs"
        }
