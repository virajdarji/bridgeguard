"""
FHWA Coding Guide PDF Parser

Extracts text from the Recording and Coding Guide PDF while
preserving structural information (page boundaries, headers,
tables) for use by the section-aware chunker.

Supports two extraction modes:
1. pdfplumber: Better table extraction
2. pypdf: Lighter weight, text-only
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from loguru import logger


class CodingGuideParser:
    """
    Parses the FHWA Recording and Coding Guide PDF into
    structured text suitable for chunking.
    """

    def __init__(self, pdf_path: str | Path):
        self.pdf_path = Path(pdf_path)
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"Coding Guide PDF not found: {self.pdf_path}")

    def extract_text(self, method: str = "pdfplumber") -> str:
        """
        Extract full text from the PDF.

        Args:
            method: "pdfplumber" (better tables) or "pypdf" (lighter).

        Returns:
            Full document text with page markers.
        """
        if method == "pdfplumber":
            return self._extract_pdfplumber()
        elif method == "pypdf":
            return self._extract_pypdf()
        else:
            raise ValueError(f"Unknown extraction method: {method}")

    def extract_with_pages(self, method: str = "pdfplumber") -> List[Dict]:
        """
        Extract text page by page, preserving page numbers.

        Returns:
            List of dicts: [{"page": int, "text": str}, ...]
        """
        if method == "pdfplumber":
            return self._extract_pages_pdfplumber()
        elif method == "pypdf":
            return self._extract_pages_pypdf()
        else:
            raise ValueError(f"Unknown extraction method: {method}")

    def _extract_pdfplumber(self) -> str:
        """Extract text using pdfplumber (better for tables)."""
        try:
            import pdfplumber
        except ImportError:
            logger.warning("pdfplumber not installed, falling back to pypdf")
            return self._extract_pypdf()

        full_text = []
        with pdfplumber.open(self.pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                # Add page marker for downstream page tracking
                full_text.append(f"\n--- PAGE {i + 1} ---\n{text}")

        result = "\n".join(full_text)
        logger.info(
            f"Extracted {len(result)} characters from {self.pdf_path.name} "
            f"({len(full_text)} pages) using pdfplumber"
        )
        return result

    def _extract_pypdf(self) -> str:
        """Extract text using pypdf (lighter weight)."""
        from pypdf import PdfReader

        reader = PdfReader(str(self.pdf_path))
        full_text = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            full_text.append(f"\n--- PAGE {i + 1} ---\n{text}")

        result = "\n".join(full_text)
        logger.info(
            f"Extracted {len(result)} characters from {self.pdf_path.name} "
            f"({len(full_text)} pages) using pypdf"
        )
        return result

    def _extract_pages_pdfplumber(self) -> List[Dict]:
        """Extract text page by page using pdfplumber."""
        try:
            import pdfplumber
        except ImportError:
            return self._extract_pages_pypdf()

        pages = []
        with pdfplumber.open(self.pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                pages.append({"page": i + 1, "text": text})

        logger.info(f"Extracted {len(pages)} pages from {self.pdf_path.name}")
        return pages

    def _extract_pages_pypdf(self) -> List[Dict]:
        """Extract text page by page using pypdf."""
        from pypdf import PdfReader

        reader = PdfReader(str(self.pdf_path))
        pages = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            pages.append({"page": i + 1, "text": text})

        logger.info(f"Extracted {len(pages)} pages from {self.pdf_path.name}")
        return pages

    def save_as_markdown(self, output_path: str | Path) -> Path:
        """
        Extract and save as a structured Markdown file.
        Useful for manual inspection and version control.
        """
        output_path = Path(output_path)
        text = self.extract_text()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")

        logger.info(f"Saved extracted text to {output_path}")
        return output_path
