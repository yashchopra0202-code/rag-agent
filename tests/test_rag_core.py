from pathlib import Path
from langchain_core.documents import Document
import rag_core


def test_load_documents_reads_txt(tmp_path):
    (tmp_path / "a.txt").write_text("hello world")
    (tmp_path / "b.txt").write_text("second file")
    docs = rag_core.load_documents(str(tmp_path))
    assert len(docs) == 2
    assert all(isinstance(d, Document) for d in docs)
    assert {d.page_content for d in docs} == {"hello world", "second file"}


def test_chunk_documents_splits_long_text():
    long = Document(page_content="x" * 1200)
    chunks = rag_core.chunk_documents([long], chunk_size=500, overlap=50)
    assert len(chunks) >= 3
    assert all(len(c.page_content) <= 500 for c in chunks)
