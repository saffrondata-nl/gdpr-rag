import logging
import sys

LOGGER = logging.getLogger("rag_demo")
LOGGER.setLevel(logging.INFO)  # Set to DEBUG for more verbose output

handler = logging.StreamHandler(sys.stdout)
handler.setLevel(logging.INFO)

formatter = logging.Formatter(fmt="%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S")
handler.setFormatter(formatter)

if not LOGGER.handlers:
    LOGGER.addHandler(handler)

logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
