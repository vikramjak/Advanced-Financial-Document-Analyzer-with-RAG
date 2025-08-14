# Advanced Financial Document Analyzer using LangChain and RAG

This project demonstrates an advanced, end-to-end pipeline for analyzing financial documents using Retrieval-Augmented Generation (RAG). It moves beyond simple extraction to create a system that can answer complex, arbitrary questions about a document's content.

## Key Technical Features:

*   **Object-Oriented Design:** The pipeline is structured into logical classes for document processing, vector store management, and chain creation.
*   **Configuration-Driven:** Key parameters (model names, chunk sizes, prompts) are managed via a `config.yaml` file, promoting modularity and easy experimentation.
*   **Retrieval-Augmented Generation (RAG):**
    *   The document is loaded, split into semantic chunks, and embedded using state-of-the-art embedding models.
    *   These embeddings are stored in a **FAISS vector store** for efficient similarity searching.
    *   The system retrieves relevant document chunks based on a user's query and provides them as context to the LLM.
*   **LangChain Expression Language (LCEL):** The RAG chain is constructed using the modern `Runnable` protocol, allowing for transparent, streamable, and easily customizable logic.
*   **Efficient Processing:** Demonstrates batch processing for embedding generation.

## Setup

1.  **Clone & Setup Environment:**
    ```
    git clone <your-repo-url>
    cd advanced_financial_analyzer
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

2.  **API Keys:**
    Create a `.env` file and add your OpenAI API key:
    ```
    OPENAI_API_KEY="your_openai_api_key_here"
    ```

3.  **Add a Sample Document:**
    Place a financial PDF in the directory and name it `sample_report.pdf`.

## How to Run

Execute the main script from the command line. It will process the document and then ask for a question to answer based on the document's content.

