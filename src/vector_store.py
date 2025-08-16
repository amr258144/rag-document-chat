"""Vector store management for RAG system."""

from typing import List, Optional
from langchain.schema import Document
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.embeddings.openai import OpenAIEmbeddings
import os


class VectorStore:
    """Manage vector storage and retrieval."""
    
    def __init__(self, persist_directory: str = "./chroma_db", use_openai: bool = False):
        self.persist_directory = persist_directory
        
        # Choose embedding model
        if use_openai and os.getenv("OPENAI_API_KEY"):
            self.embeddings = OpenAIEmbeddings()
        else:
            # Use free local embeddings
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
        
        self.vectorstore = None
    
    def create_vectorstore(self, documents: List[Document]) -> None:
        """Create vector store from documents."""
        print(f"Creating vector store with {len(documents)} document chunks...")
        
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        print("Vector store created successfully!")
    
    def load_vectorstore(self) -> bool:
        """Load existing vector store."""
        try:
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
            return True
        except Exception as e:
            print(f"Could not load existing vector store: {e}")
            return False
    
    def search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents."""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")
        
        return self.vectorstore.similarity_search(query, k=k)
    
    def get_retriever(self, k: int = 4):
        """Get retriever for RAG chain."""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")
        
        return self.vectorstore.as_retriever(search_kwargs={"k": k})
