import logging
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ChainBuilder:
    def __init__(self, config):
        self.config = config
        self.llm_config = config['llm']
        self.retriever_config = config['retriever']
        self.prompt_config = config['prompt']
        self.llm = ChatOpenAI(
            model_name=self.llm_config['model_name'],
            temperature=self.llm_config['temperature']
        )

    def build_rag_chain(self, retriever):
        """Builds a RAG chain using LCEL."""
        logging.info("Building the RAG chain...")

        prompt = ChatPromptTemplate.from_template(self.prompt_config['template'])

        # This is the LangChain Expression Language (LCEL) chain
        rag_chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        logging.info("RAG chain built successfully.")
        return rag_chain
