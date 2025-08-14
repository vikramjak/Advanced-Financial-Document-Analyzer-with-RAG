import yaml
import logging
from dotenv import load_dotenv

from document_processor import DocumentProcessor
from chain_builder import ChainBuilder

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_config(config_path="config.yaml"):
    """Loads configuration from a YAML file."""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logging.error(f"Configuration file not found at {config_path}")
        return None
    except yaml.YAMLError as e:
        logging.error(f"Error parsing YAML file: {e}")
        return None

def main():
    # Load environment variables (for API keys)
    load_dotenv()

    # Load configuration
    config = load_config()
    if not config:
        return

    # 1. Process the document and create a vector store
    doc_processor = DocumentProcessor(config)
    vector_store = doc_processor.create_vector_store()
    if not vector_store:
        logging.error("Failed to create vector store. Exiting.")
        return

    # Set up the retriever
    retriever = vector_store.as_retriever(
        search_kwargs={"k": config['retriever']['k_value']}
    )

    # 2. Build the RAG chain
    chain_builder = ChainBuilder(config)
    rag_chain = chain_builder.build_rag_chain(retriever)

    # 3. Ask a question
    print("\n--- Document Analysis System Ready ---")
    print("Ask a question about the content of the financial report.")
    
    while True:
        question = input("\nYour Question: ")
        if question.lower() in ['exit', 'quit']:
            break

        logging.info(f"Invoking chain with question: '{question}'")
        
        # Stream the response for a better user experience
        print("\nAssistant's Answer:")
        full_response = ""
        for chunk in rag_chain.stream(question):
            print(chunk, end="", flush=True)
            full_response += chunk
        
        print("\n" + "-"*40)

if __name__ == "__main__":
    main()
