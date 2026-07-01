from pathlib import Path
from typing import Dict, List, Tuple

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from .config import OPENAI_API_KEY, OPENAI_CHAT_MODEL, OPENAI_EMBEDDING_MODEL, VECTOR_DIR


SYSTEM_PROMPT = """You are a strict Document Q&A Assistant.

Rules:
1. Answer ONLY using the provided document context.
2. If the answer is not present in the context, say: "I could not find this in the uploaded documents."
3. Do not use outside knowledge.
4. Include short source citations using file name and page number when available.
5. Be clear, concise, and helpful.
"""


def ensure_api_key() -> None:
    if not OPENAI_API_KEY or OPENAI_API_KEY == "your_openai_api_key_here":
        raise RuntimeError("OPENAI_API_KEY is missing. Add it in the .env file.")


def split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=160,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_documents(documents)


def create_vectorstore(documents: List[Document]) -> FAISS:
    ensure_api_key()
    chunks = split_documents(documents)
    embeddings = OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL, api_key=OPENAI_API_KEY)
    return FAISS.from_documents(chunks, embeddings)


def save_vectorstore(vectorstore: FAISS, name: str = "default") -> Path:
    path = VECTOR_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(path))
    return path


def load_vectorstore(name: str = "default") -> FAISS:
    ensure_api_key()
    path = VECTOR_DIR / name
    embeddings = OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL, api_key=OPENAI_API_KEY)
    return FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)


def format_context(docs: List[Document]) -> str:
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "N/A")
        blocks.append(
            f"[Source {i}: {source}, page {page}]\n{doc.page_content}"
        )
    return "\n\n".join(blocks)


def build_sources(docs: List[Document]) -> List[Dict]:
    seen = set()
    sources = []
    for doc in docs:
        key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content[:80])
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", "N/A"),
            "preview": doc.page_content[:260] + ("..." if len(doc.page_content) > 260 else ""),
        })
    return sources


def answer_question(vectorstore: FAISS, question: str, k: int = 5) -> Tuple[str, List[Dict]]:
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(question)
    context = format_context(docs)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Document context:\n{context}\n\nQuestion: {question}\n\nAnswer strictly from the context.")
    ])

    llm = ChatOpenAI(
        model=OPENAI_CHAT_MODEL,
        temperature=0,
        api_key=OPENAI_API_KEY,
    )

    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})
    return response.content, build_sources(docs)


def summarize_documents(vectorstore: FAISS) -> str:
    docs = vectorstore.similarity_search("overview summary main topics", k=8)
    context = format_context(docs)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Create a short structured summary of these uploaded documents using only the context:\n{context}")
    ])
    llm = ChatOpenAI(model=OPENAI_CHAT_MODEL, temperature=0, api_key=OPENAI_API_KEY)
    return (prompt | llm).invoke({"context": context}).content
