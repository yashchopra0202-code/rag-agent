from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_voyageai import VoyageAIEmbeddings

EMBED_MODEL = "voyage-3.5"  # confirmed in Task 1


def get_embeddings() -> VoyageAIEmbeddings:
    return VoyageAIEmbeddings(model=EMBED_MODEL)


def load_documents(data_dir: str) -> list[Document]:
    loader = DirectoryLoader(data_dir, glob="*.txt", loader_cls=TextLoader)
    return loader.load()


def chunk_documents(docs, chunk_size: int = 500, overlap: int = 50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap
    )
    return splitter.split_documents(docs)
