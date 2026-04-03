import re
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import nltk

# Ensure punkt is available for sentence tokenization
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    section: Optional[str] = None
    start_char: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

class NaiveChunker:
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, doc_id: str, text: str) -> List[Chunk]:
        chunks = []
        start = 0
        idx = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            chunk_id = f"{doc_id}_naive_{idx:04d}"
            chunks.append(Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                text=chunk_text,
                start_char=start
            ))
            start += (self.chunk_size - self.overlap)
            idx += 1
            if start >= len(text):
                break
        return chunks

class SemanticChunker:
    def __init__(self, min_chunk_size: int = 150, max_chunk_size: int = 800, merge_threshold: int = 100):
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.merge_threshold = merge_threshold
        
        # Regex patterns for heading detection
        self.patterns = [
            r'^\s*\d+(\.\d+)*[\.\)]\s+[A-Z]', # Numbered sections
            r'^\s*[A-Z][A-Z\s&/]{4,}\s*$',     # ALL CAPS headings
            r'^\s*(I{1,3}|IV|V|VI{0,3}|IX|X)[\.\)]\s+', # Roman numerals
            r'^\s*SCHEDULE\s*["\-–]?\s*[A-Z"]+', # Schedule markers
            r'^\s*(Loan|Security|Repayment|Interest|Fees?|Customer|Recovery|Disbursement|Default|Assignment|Borrower)' # Financial
        ]

    def _is_heading(self, line: str) -> bool:
        for pattern in self.patterns:
            if re.match(pattern, line.strip()):
                return True
        return False

    def _split_sentences(self, text: str) -> List[str]:
        try:
            return nltk.sent_tokenize(text)
        except:
            # Fallback for sentence splitting if nltk fails
            return re.split(r'(?<=[.!?])\s+', text)

    def chunk(self, doc_id: str, full_text: str) -> List[Chunk]:
        # Implementation of the semantic chunking strategy
        
        # Step 1: Detect section headings and group lines
        lines = full_text.split('\n')
        sections = []
        current_section_name = "Introduction"
        current_section_content = []
        
        for line in lines:
            if self._is_heading(line):
                # If we have content in the previous section, save it
                if current_section_content:
                    sections.append((current_section_name, "\n".join(current_section_content)))
                current_section_name = line.strip()
                current_section_content = [line]
            else:
                current_section_content.append(line)
        
        # Add the last section
        if current_section_content:
            sections.append((current_section_name, "\n".join(current_section_content)))

        # Step 2: Split by paragraph boundaries (double newlines) and refine
        refined_chunks = []
        total_char_offset = 0
        
        for section_name, section_text in sections:
            paragraphs = section_text.split('\n\n')
            
            # Step 3: Merge tiny paragraphs (merge_threshold)
            merged_paragraphs = []
            if paragraphs:
                current_p = paragraphs[0]
                for next_p in paragraphs[1:]:
                    if len(current_p) < self.merge_threshold:
                        current_p += " " + next_p
                    else:
                        merged_paragraphs.append(current_p)
                        current_p = next_p
                merged_paragraphs.append(current_p)
            
            # Step 4: Split oversized paragraphs at sentence boundaries (max_chunk_size)
            for p in merged_paragraphs:
                p_offset = full_text.find(p, total_char_offset)
                if p_offset == -1: p_offset = total_char_offset # fallback
                
                if len(p) > self.max_chunk_size:
                    sentences = self._split_sentences(p)
                    current_chunk_text = ""
                    chunk_start_offset = p_offset
                    
                    for sent in sentences:
                        if len(current_chunk_text) + len(sent) > self.max_chunk_size and current_chunk_text:
                            # Save current chunk if it meets min_size
                            if len(current_chunk_text.strip()) >= self.min_chunk_size:
                                refined_chunks.append({
                                    'text': current_chunk_text.strip(),
                                    'section': section_name,
                                    'start_char': chunk_start_offset
                                })
                            chunk_start_offset += len(current_chunk_text)
                            current_chunk_text = sent
                        else:
                            current_chunk_text += " " + sent
                    
                    if current_chunk_text.strip() and len(current_chunk_text.strip()) >= self.min_chunk_size:
                        refined_chunks.append({
                            'text': current_chunk_text.strip(),
                            'section': section_name,
                            'start_char': chunk_start_offset
                        })
                elif len(p.strip()) >= self.min_chunk_size:
                    refined_chunks.append({
                        'text': p.strip(),
                        'section': section_name,
                        'start_char': p_offset
                    })
                
                total_char_offset = p_offset + len(p)

        # Step 5: Convert to Chunk objects with unique IDs
        final_chunks = []
        for i, rc in enumerate(refined_chunks):
            chunk_id = f"{doc_id}_semantic_{i:04d}"
            final_chunks.append(Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                text=rc['text'],
                section=rc['section'],
                start_char=rc['start_char']
            ))
            
        return final_chunks
