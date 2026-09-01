import os
import pytest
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


def test_format_docs_joins_with_blank_lines():
    docs = [Document(page_content="one"), Document(page_content="two")]
    assert rag_core.format_docs(docs) == "one\n\ntwo"


def test_reset_index_dir_removes_existing(tmp_path):
    target = tmp_path / "chroma"
    target.mkdir()
    (target / "some_file.txt").write_text("data")
    rag_core.reset_index_dir(str(target))
    assert not target.exists()


def test_reset_index_dir_noop_when_absent(tmp_path):
    target = tmp_path / "does_not_exist"
    assert not target.exists()
    rag_core.reset_index_dir(str(target))
    assert not target.exists()


@pytest.mark.skipif(
    not os.getenv("VOYAGE_API_KEY"), reason="needs VOYAGE_API_KEY"
)
def test_build_and_retrieve_roundtrip(tmp_path):
    chunks = [
        Document(page_content="The capital of France is Paris."),
        Document(page_content="Bananas are a yellow fruit."),
    ]
    persist = str(tmp_path / "chroma")
    store = rag_core.build_index(chunks, persist)
    retriever = rag_core.get_retriever(store, k=1)
    hits = retriever.invoke("What is the capital of France?")
    assert hits
    assert "Paris" in hits[0].page_content
