from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from llama_index.core import Document

# =============================================================================
# Metadata Data Structures
# =============================================================================

@dataclass(frozen=True)
class ContractMetadata:
    """
    Represents the core metadata extracted from a legal document.
    """
    document_type: str | None = None
    execution_date: str | None = None
    governing_law: str | None = None
    target_company: str | None = None
    acquiring_company: str | None = None

    def as_dict(self) -> dict[str, str]:
        """
        Converts the populated metadata fields into a dictionary format.

        Returns:
            A dictionary containing the available metadata key-value pairs.
        """
        metadata: dict[str, str] = {}
        if self.document_type:
            metadata["Document_Type"] = self.document_type
        if self.execution_date:
            metadata["Execution_Date"] = self.execution_date
        if self.governing_law:
            metadata["Governing_Law"] = self.governing_law
        if self.target_company:
            metadata["Target_Company"] = self.target_company
        if self.acquiring_company:
            metadata["Acquiring_Company"] = self.acquiring_company
        return metadata

# =============================================================================
# Extraction Regex Patterns
# =============================================================================

TITLE_PATTERN = re.compile(r"^[A-Z0-9&',()./\-\s]{10,}$")
DATE_PATTERN = re.compile(r"Dated as of ([A-Z][a-z]+\s+\d{1,2},\s+\d{4})", re.IGNORECASE)
GOVERNING_LAW_PATTERN = re.compile(r"laws? of the (State of [A-Za-z ]+)", re.IGNORECASE)
PARTY_SECTION_PATTERN = re.compile(r"AGREEMENT AND PLAN OF MERGER\s+among\s+(.+?)\s+Dated as of", re.IGNORECASE | re.DOTALL)
SMALL_WORDS = {"and", "or", "of", "the", "to", "in", "for", "on", "at", "by", "with", "from", "into"}

# =============================================================================
# Extraction and Formatting Functions
# =============================================================================

def normalize_title(title: str) -> str:
    """
    Normalizes a document title by standardizing its capitalization and spacing.

    Args:
        title: The raw title string extracted from the document.

    Returns:
        The fully normalized title string.
    """
    parts = [part for part in re.split(r"\s+", title.strip()) if part]
    normalized_parts: list[str] = []
    last_index = len(parts) - 1
    
    for index, part in enumerate(parts):
        if part.isupper():
            lower_part = part.lower()
            if index > 0 and index < last_index and lower_part in SMALL_WORDS:
                normalized_parts.append(lower_part)
            else:
                normalized_parts.append(lower_part.capitalize())
        else:
            normalized_parts.append(part)
            
    return " ".join(normalized_parts)


def extract_document_type(text: str) -> str | None:
    """
    Extracts the document type from the text by matching specific title patterns.
    Validates word count to ensure accurate title capture.

    Args:
        text: The raw text of the document.

    Returns:
        The identified document type, or None if no match is found.
    """
    fallback_title = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
            
        if TITLE_PATTERN.match(stripped) and "TABLE OF CONTENTS" not in stripped:
            if len(stripped.split()) <= 12:
                normalized = normalize_title(stripped)
                if "Agreement and Plan of Merger" in normalized:
                    return "Agreement and Plan of Merger"
                fallback_title = normalized
                
    return fallback_title


def extract_execution_date(text: str) -> str | None:
    """
    Locates and extracts the execution date of the agreement.

    Args:
        text: The raw text of the document.

    Returns:
        The extracted execution date string, or None if no date is matched.
    """
    match = DATE_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    return None


def extract_governing_law(text: str) -> str | None:
    """
    Identifies the state of governing law within the contract text.

    Args:
        text: The raw text of the document.

    Returns:
        The formatted governing law state, or None if unidentifiable.
    """
    match = GOVERNING_LAW_PATTERN.search(text)
    if match:
        value = match.group(1).strip()
        return " ".join(part.capitalize() if part.lower() != "of" else "of" for part in value.split())
        
    if "maryland" in text.lower():
        return "State of Maryland"
        
    return None


def _split_party_block(party_block: str) -> list[str]:
    """
    Splits a continuous text block containing party names into individual party strings.

    Args:
        party_block: The raw multiline text block containing the involved parties.

    Returns:
        A list of strings representing the potential party names.
    """
    candidates: list[str] = []
    for line in party_block.splitlines():
        stripped = line.strip(" ,;\t")
        if not stripped:
            continue
        if stripped.lower() == "and":
            continue
        candidates.append(stripped)
        
    return candidates


def _normalize_party_name(name: str) -> str:
    """
    Normalizes a specific party name by fixing spacing and applying title case.

    Args:
        name: The raw name of the corporate entity or party.

    Returns:
        The formatted and normalized party name.
    """
    return re.sub(r"\s+", " ", name).title().strip()


def extract_parties(text: str) -> tuple[str | None, str | None]:
    """
    Extracts both the target company and the acquiring company from the agreement.
    Verifies sufficient entity items are found before returning.

    Args:
        text: The raw text of the document.

    Returns:
        A tuple containing the target company and acquiring company respectively.
    """
    match = PARTY_SECTION_PATTERN.search(text)
    if not match:
        return None, None

    parties = _split_party_block(match.group(1))
    
    if len(parties) < 3:
        return None, None

    acquiring_company = _normalize_party_name(parties[0])
    target_company = _normalize_party_name(parties[2])
    
    return target_company, acquiring_company


def extract_contract_metadata(text: str) -> ContractMetadata:
    """
    Aggregates multiple extraction rules to build a complete metadata profile for the contract.

    Args:
        text: The raw text of the document.

    Returns:
        A populated dataclass instance containing all extracted entity metadata.
    """
    document_type = extract_document_type(text)
    execution_date = extract_execution_date(text)
    governing_law = extract_governing_law(text)
    target_company, acquiring_company = extract_parties(text)
    
    return ContractMetadata(
        document_type=document_type,
        execution_date=execution_date,
        governing_law=governing_law,
        target_company=target_company,
        acquiring_company=acquiring_company,
    )


def enrich_documents(documents: Sequence[Document]) -> list[Document]:
    """
    Iterates over a sequence of documents and enriches their existing metadata 
    with extracted legal metadata.

    Args:
        documents: A sequence of Document objects to be processed.

    Returns:
        A new list of Document objects featuring the enriched metadata attributes.
    """
    enriched_documents: list[Document] = []
    for document in documents:
        metadata = dict(document.metadata or {})
        metadata.update(extract_contract_metadata(document.text).as_dict())
        enriched_documents.append(Document(text=document.text, metadata=metadata))
        
    return enriched_documents


def extract_metadata_for_collection(documents: Iterable[Document]) -> list[dict[str, str]]:
    """
    Bulk processes a collection of documents to extract metadata dictionaries for each.

    Args:
        documents: An iterable collection of Document objects.

    Returns:
        A list containing the metadata dictionaries extracted from the documents.
    """
    return [extract_contract_metadata(document.text).as_dict() for document in documents]

# =============================================================================
# Document Slicing and Sectioning Logic
# =============================================================================

def _split_into_subsections(content: str, article_label: str, is_def: bool = False) -> list[dict]:
    """
    Splits an exceptionally massive article block into its individual sub-sections 
    to preserve memory context limits during embedding.
    """
    subsection_pattern = re.compile(r'^\s*(?:Section\s+)?(\d+\.\d+\.?)\s+([A-Z].*)', re.MULTILINE)
    
    parts = subsection_pattern.split(content)
    
    if len(parts) == 1:
        return [{"title": article_label, "content": content, "is_definition": is_def}]
        
    subsections = []
    if parts[0].strip():
        subsections.append({
            "title": f"{article_label} - Intro",
            "content": parts[0].strip(),
            "is_definition": is_def
        })
        
    for index in range(1, len(parts), 3):
        sec_num = parts[index].strip()
        sec_title = parts[index+1].strip()
        sec_body = parts[index+2].strip()
        
        subsections.append({
            "title": f"{article_label} ({sec_num} {sec_title})",
            "content": f"{sec_num} {sec_title}\n{sec_body}",
            "is_definition": is_def
        })
        
    return subsections


def preprocess_and_section(text: str) -> list[dict]:
    """
    Slices the contract into natural sections, completely bypassing the table of contents.
    Identifies definitions and permanently drops boilerplate sections for optimized chunking.
    """
    text = "\n".join([line for line in text.splitlines() if line.strip()])
    sections = []
    preamble_pattern = re.compile(
        r'(?i)(AGREEMENT AND PLAN OF MERGER,?\s*dated as of.*?NOW,?\s*THEREFORE.*?)(?=\s*ARTICLE\s+(?:1|I)\b)', 
        re.DOTALL
    )
    
    preamble_match = preamble_pattern.search(text)
    
    if preamble_match:
        sections.append({
            "title": "Preamble and Recitals",
            "content": preamble_match.group(1).strip(),
            "is_definition": True 
        })
        # Slice the text to start exactly at the real Article I, safely ignoring the TOC
        text = text[preamble_match.end():]
        
    banned_sections = [
        "notices", "governing law", "counterparts", "severability", 
        "amendments", "waiver", "expenses", "entire agreement", 
        "jurisdiction", "assignment", "specific performance"
    ]

    section_pattern = re.compile(r'^\s*(ARTICLE|ANNEX|EXHIBIT)\s+([IVXLCDM\d]+|[A-Z])\b', re.MULTILINE | re.IGNORECASE)
    parts = section_pattern.split(text)
    
    for index in range(1, len(parts), 3):
        sec_type = parts[index].upper()       
        sec_num = parts[index+1].upper()      
        content = parts[index+2].strip()
        
        article_label = f"{sec_type} {sec_num}"
        
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        heading = lines[0].lower() if lines else ""
        
        # Protect termination clauses from being caught by secondary filter words
        if any(banned in heading for banned in banned_sections):
            if "termination" not in heading:
                print(f"   -> 🗑️  Dropping boilerplate section: {article_label}")
                continue
            
        is_def = False
        
        if sec_type == "ARTICLE":
            if "definition" in heading or "certain terms" in heading:
                is_def = True
            elif re.search(r'(?i)(As used in this Agreement|For purposes of this Agreement|Certain Definitions)', content[:1500]):
                is_def = True
                
        full_content = article_label + "\n" + content
        
        if len(full_content) > 35000 and sec_type == "ARTICLE":
            sub_sections = _split_into_subsections(content, article_label, is_def)
            print(f"   -> ✂️  Section '{article_label}' exceeded 35,000 chars. Split into {len(sub_sections)} subsections.")
            sections.extend(sub_sections)
        else:
            sections.append({
                "title": article_label + (f" - {lines[0]}" if lines else ""),
                "content": full_content,
                "is_definition": is_def
            })
        
    return sections