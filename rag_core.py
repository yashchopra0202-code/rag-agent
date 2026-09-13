import os
import shutil
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_voyageai import VoyageAIEmbeddings
from langchain_chroma import Chroma

EMBED_MODEL = "voyage-3.5"  # confirmed in Task 1


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise SystemExit(
            f"Missing {name}. Copy .env.example to .env and set it."
        )
    return value


def get_embeddings() -> VoyageAIEmbeddings:
    return VoyageAIEmbeddings(model=EMBED_MODEL)


def load_documents(data_dir: str) -> list[Document]:
    """Load every .txt and .pdf file under data_dir as LangChain Documents.

    .txt files load as one Document each; .pdf files load as one Document
    per page. Both feed the same chunk -> embed -> index pipeline.
    """
    txt_loader = DirectoryLoader(data_dir, glob="*.txt", loader_cls=TextLoader)
    pdf_loader = DirectoryLoader(data_dir, glob="*.pdf", loader_cls=PyPDFLoader)
    return txt_loader.load() + pdf_loader.load()


def chunk_documents(docs, chunk_size: int = 500, overlap: int = 50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap
    )
    return splitter.split_documents(docs)


def reset_index_dir(persist_dir: str) -> None:
    """Remove the persisted index directory if it exists, so a fresh build replaces it."""
    if os.path.isdir(persist_dir):
        shutil.rmtree(persist_dir)


def build_index(chunks, persist_dir: str) -> Chroma:
    return Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=persist_dir,
    )


def load_index(persist_dir: str) -> Chroma:
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=get_embeddings(),
    )


def get_retriever(store: Chroma, k: int = 4):
    return store.as_retriever(search_kwargs={"k": k})


def format_docs(docs) -> str:
    return "\n\n".join(d.page_content for d in docs)
