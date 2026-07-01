from pathlib import Path
from typing import Iterable, List
from pypdf import PdfReader
from langchain_core.documents import Document


def load_pdf(path: Path) -> List[Document]:
    """Load PDF pages as LangChain Documents with page metadata."""
    reader = PdfReader(str(path))
    docs: List[Document] = []

    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = " ".join(text.split())
        if text.strip():
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": path.name,
                        "page": index,
                        "file_path": str(path),
                    },
                )
            )

    return docs


def load_txt(path: Path) -> List[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [
        Document(
            page_content=text,
            metadata={"source": path.name, "page": 1, "file_path": str(path)},
        )
    ]


def load_documents(paths: Iterable[Path]) -> List[Document]:
    all_docs: List[Document] = []

    for path in paths:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            all_docs.extend(load_pdf(path))
        elif suffix in [".txt", ".md"]:
            all_docs.extend(load_txt(path))

    return all_docs
