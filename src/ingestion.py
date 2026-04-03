import os
import fitz
import re
from dataclasses import dataclass, field
from typing import List, Dict, Any

@dataclass
class Document:
    doc_id: str
    filename: str
    pages: List[str]
    full_text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

def load_pdf(filepath: str) -> Document:
    """Load a single PDF and extract text page by page."""
    filename = os.path.basename(filepath)
    doc_id = filename.replace('.pdf', '').lower().replace(' ', '_')
    
    doc = fitz.open(filepath)
    pages_text = []
    
    for page in doc:
        text = page.get_text("text")
        # Clean whitespace artifacts
        text = re.sub(r'\s+', ' ', text).strip()
        pages_text.append(text)
    
    full_text = "\n".join(pages_text)
    metadata = {
        "num_pages": len(doc),
        "filepath": filepath
    }
    
    doc.close()
    return Document(doc_id=doc_id, filename=filename, pages=pages_text, full_text=full_text, metadata=metadata)

def load_corpus(data_dir: str) -> List[Document]:
    """Load all PDF documents from the specified directory."""
    documents = []
    if not os.path.exists(data_dir):
        return []
        
    for filename in os.listdir(data_dir):
        if filename.endswith(".pdf"):
            filepath = os.path.join(data_dir, filename)
            documents.append(load_pdf(filepath))
    return documents
