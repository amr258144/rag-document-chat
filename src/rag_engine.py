"""RAG engine with fallback search-only mode."""

from typing import Optional, List
from langchain_community.llms import OpenAI
from langchain_community.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from src.vector_store import VectorStore
import os


class RAGEngine:
    """Main RAG engine for question answering."""
    
    def __init__(self, vector_store: VectorStore, use_openai: bool = False):
        self.vector_store = vector_store
        self.use_openai = use_openai
        self.qa_chain = None
        self.llm = None
        
        # Check for valid API key (CHANGED: Better validation)
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key and api_key.startswith("sk-") and len(api_key) > 20:
            print("🤖 Using OpenAI GPT-3.5-turbo for responses...")
            try:
                self.llm = ChatOpenAI(
                    model_name="gpt-3.5-turbo",
                    temperature=0.1,
                    openai_api_key=api_key
                )
            except Exception as e:
                print(f"❌ Error initializing OpenAI: {e}")
                self.llm = None
        else:
            print("ℹ️  No valid OpenAI API key found - using search-only mode")
            self.llm = None
    
    def setup_qa_chain(self):
        """Set up the QA chain."""
        if not self.llm:
            raise ValueError("LLM not available - using search-only mode")
        
        prompt_template = """Use the following pieces of context to answer the question at the end. 
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        Be concise and helpful in your response.

        Context: {context}

        Question: {question}
        
        Answer: """
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.get_retriever(),
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )
    
    def ask(self, question: str) -> dict:
        """Ask a question and get an answer with sources."""
        # CHANGED: Auto-fallback to search-only if no LLM
        if self.llm:
            if not self.qa_chain:
                self.setup_qa_chain()
            result = self.qa_chain({"query": question})
            return {
                "answer": result["result"],
                "sources": [doc.page_content[:200] + "..." for doc in result["source_documents"]]
            }
        else:
            return self.search_only(question)
    
    def search_only(self, question: str) -> dict:
        """Search for relevant documents without LLM generation."""
        # NEW METHOD: Works without OpenAI API
        print("🔍 Searching documents (no AI generation)...")
        relevant_docs = self.vector_store.search(question, k=3)
        
        if not relevant_docs:
            return {
                "answer": "No relevant documents found for your question.",
                "sources": []
            }
        
        # Format the search results nicely
        answer_parts = ["📄 Here are the most relevant sections from your documents:\n"]
        
        for i, doc in enumerate(relevant_docs, 1):
            content = doc.page_content.strip()
            answer_parts.append(f"**Section {i}:**\n{content}\n")
        
        return {
            "answer": "\n".join(answer_parts),
            "sources": [doc.page_content[:200] + "..." for doc in relevant_docs]
        }
