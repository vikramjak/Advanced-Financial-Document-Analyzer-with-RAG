import logging
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class DocumentProcessor:
    def __init__(self, config):
        self.config = config['document_processing']
        self.embedding_config = config['embedding_model']
        self.loader = PyPDFLoader(self.config['file_path'])
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config['chunk_size'],
            chunk_overlap=self.config['chunk_overlap']
        )
        self.embedding_model = OpenAIEmbeddings(model=self.embedding_config['name'])

    def create_vector_store(self):
        """Loads, splits, and embeds the document into a FAISS vector store."""
        try:
            logging.info(f"Loading document from {self.config['file_path']}...")
            docs = self.loader.load()
            if not docs:
                logging.error("No documents were loaded. Check the PDF file.")
                return None

            logging.info(f"Splitting document into chunks...")
            chunks = self.text_splitter.split_documents(docs)
            logging.info(f"Document split into {len(chunks)} chunks.")

            logging.info("Creating FAISS vector store from document chunks...")
            vector_store = FAISS.from_documents(chunks, self.embedding_model)
            logging.info("Vector store created successfully.")
            return vector_store

        except FileNotFoundError:
            logging.error(f"Error: The file {self.config['file_path']} was not found.")
            return None
        except Exception as e:
            logging.error(f"An unexpected error occurred during vector store creation: {e}")
            return None
