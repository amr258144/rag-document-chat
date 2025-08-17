"""Document loader with improved chunking strategy."""

import os
from typing import List
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


class DocumentLoader:
    """Load and process documents for RAG with improved chunking."""
    
    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Improved text splitter with better separators
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=[
                "\n\n",      # Paragraph breaks
                "\n",        # Line breaks
                ". ",        # Sentence endings
                "! ",        # Exclamation endings
                "? ",        # Question endings
                "; ",        # Semicolon breaks
                ", ",        # Comma breaks
                " ",         # Word breaks
                ""           # Character breaks (last resort)
            ],
            length_function=len,
            is_separator_regex=False,
        )
    
    def load_pdf(self, file_path: str) -> List[Document]:
        """Load PDF document with improved chunking."""
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        return self.text_splitter.split_documents(documents)
    
    def load_text(self, file_path: str) -> List[Document]:
        """Load text document with improved chunking."""
        loader = TextLoader(file_path, encoding='utf-8')
        documents = loader.load()
        return self.text_splitter.split_documents(documents)
    
    def load_directory(self, directory_path: str) -> List[Document]:
        """Load all supported documents from directory."""
        documents = []
        supported_files = []
        
        for filename in os.listdir(directory_path):
            file_path = os.path.join(directory_path, filename)
            
            if filename.lower().endswith('.pdf'):
                documents.extend(self.load_pdf(file_path))
                supported_files.append(filename)
            elif filename.lower().endswith('.txt'):
                documents.extend(self.load_text(file_path))
                supported_files.append(filename)
        
        print(f"📁 Loaded files: {', '.join(supported_files)}")
        return documents
