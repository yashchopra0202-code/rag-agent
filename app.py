import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import rag_core

PERSIST_DIR = "chroma_db"
MODEL = "claude-haiku-4-5"

PROMPT = ChatPromptTemplate.from_template(
    "Answer the question using ONLY the context below. "
    "If the answer is not in the context, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)


def build_chain():
    store = rag_core.load_index(PERSIST_DIR)
    retriever = rag_core.get_retriever(store, k=4)
    llm = ChatAnthropic(model=MODEL, max_tokens=1024)
    return (
        {"context": retriever | rag_core.format_docs,
         "question": RunnablePassthrough()}
        | PROMPT | llm | StrOutputParser()
    )


def main() -> None:
    load_dotenv()
    rag_core.require_env("ANTHROPIC_API_KEY")
    rag_core.require_env("VOYAGE_API_KEY")
    if not os.path.isdir(PERSIST_DIR):
        raise SystemExit("No index found. Run `python ingest.py` first.")

    chain = build_chain()
    print("Ask a question about your articles (type 'exit' to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        try:
            print("\n" + chain.invoke(question))
        except KeyboardInterrupt:
            print()
            break
        except Exception as e:  # noqa: BLE001 - surface a clean message
            print(f"Error contacting the model: {e}")


if __name__ == "__main__":
    main()
