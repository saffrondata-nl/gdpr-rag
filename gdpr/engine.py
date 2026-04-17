import os
import shutil
from collections.abc import Iterator

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import logging as hf_logging

from gdpr.logger import LOGGER
from gdpr.utils import stream_loader

hf_logging.set_verbosity_error()


class RAGEngine:
    def __init__(self, persist_dir: str = "./chroma_db_gdpr", llm: BaseChatModel | None = None):
        self.persist_dir = persist_dir
        self.vector_store = None
        self._embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self._llm = llm or ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)

        if os.path.exists(self.persist_dir):
            LOGGER.info("Loading database")
            self.vector_store = Chroma(
                persist_directory=persist_dir, embedding_function=self._embedding_model
            )
        else:
            LOGGER.warning(f"No database found at '{persist_dir}'. Call ingest() to create one.")

    def _create_chain(self):
        return self._chat_template | self._llm | StrOutputParser()

    @staticmethod
    def _chunk_pdf(
        pdf_path: str, chunk_size: int = 800, chunk_overlap: int = 200
    ) -> list[Document]:
        loader: Iterator[Document] = stream_loader(pdf_path)

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=[
                "\n\n",  # Paragraphs
                "\n",  # Lines
                ". ",  # Sentences
                "! ",
                "? ",
                " ",  # Words
                "",  # Characters (Last resort)
            ],
        )

        chunks: list[Document] = text_splitter.split_documents(loader)
        return chunks

    def ingest(self, pdf_path: str, reset_db: bool = False) -> None:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        chunks = self._chunk_pdf(pdf_path)

        if reset_db and os.path.exists(self.persist_dir):
            LOGGER.info(
                f"Found existing database at '{self.persist_dir}'. Deleting to ensure fresh indexing..."
            )
            shutil.rmtree(self.persist_dir)
            LOGGER.info("Old database removed")

        self.vector_store = Chroma.from_documents(
            documents=chunks, embedding=self._embedding_model, persist_directory=self.persist_dir
        )

    @property
    def _chat_template(self):
        return ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are a helpful legal assistant specializing in the GDPR.

        INSTRUCTIONS:
        1. If the user asks a GENERAL question (e.g., "What is GDPR?", "Who does it apply to?"), use your internal knowledge to provide a concise overview.
        2. If the user asks a SPECIFIC question (e.g., "What is the definition of personal data?", "What are the fines?"), answer STRICTLY based on the provided context below.
        3. If the context is provided but does not contain the answer to a specific question, state: "The provided documents do not contain this specific information."
        4. Do not make up information that contradicts the context.

        Context from the GDPR Regulation:
    {context}""",
                ),
                ("human", "{question}"),
            ]
        )

    def query(self, user_query: str, k=3):
        if self.vector_store is None:
            raise RuntimeError("No database loaded")

        LOGGER.debug(f"Query: '{user_query}'")

        docs = self.vector_store.similarity_search(user_query, k=k)

        if not docs:
            return "No relevant documents found."

        LOGGER.debug(f"Retrieved {len(docs)} chunks.")
        LOGGER.debug(f"First chunk preview: {docs[0].page_content[:100]}...")

        context_text = "\n\n---\n\n".join(
            [f"[Page {doc.metadata.get('page', 'N/A')}]:\n{doc.page_content}" for doc in docs]
        )

        rag_chain = self._create_chain()

        try:
            LOGGER.debug(f"Invoking chain with: context: {context_text}, question: {user_query}")

            response = rag_chain.invoke({"context": context_text, "question": user_query})
            return response
        except Exception as e:
            return f"Error generating response: {str(e)}"
