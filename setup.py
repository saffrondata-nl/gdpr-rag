from gdpr.engine import RAGEngine
from gdpr.logger import LOGGER


def load() -> None:
    LOGGER.info("Regenerating vector database")
    pdf_path: str = "./data/CELEX_32016R0679_EN_TXT.pdf"

    chat = RAGEngine()
    chat.ingest(pdf_path, reset_db=True)


if __name__ == "__main__":
    load()
