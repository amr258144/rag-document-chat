"""RAG engine with better sentence extraction."""

from typing import Optional, List
from langchain_community.llms import OpenAI
from langchain_community.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from src.vector_store import VectorStore
import os
import re


class RAGEngine:
    """Main RAG engine with improved answer extraction."""
    
    def __init__(self, vector_store: VectorStore, use_openai: bool = False):
        self.vector_store = vector_store
        self.use_openai = use_openai
        self.qa_chain = None
        self.llm = None
        
        # Check for valid API key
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
    
    def extract_key_terms(self, question: str) -> List[str]:
        """Extract key terms from question with better filtering."""
        question_lower = question.lower()
        
        # Enhanced stop words
        stop_words = {
            'what', 'how', 'why', 'when', 'where', 'who', 'which', 'whose',
            'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during',
            'before', 'after', 'above', 'below', 'between', 'among', 'can', 'could',
            'should', 'would', 'will', 'shall', 'may', 'might', 'must', 'do', 'does', 'did'
        }
        
        # Extract meaningful terms (3+ characters, not stop words)
        words = re.findall(r'\b\w+\b', question_lower)
        key_terms = [word for word in words if word not in stop_words and len(word) >= 3]
        
        return key_terms
    
    def calculate_relevance_score(self, text: str, key_terms: List[str]) -> float:
        """Calculate how relevant text is to the question."""
        text_lower = text.lower()
        score = 0
        total_terms = len(key_terms)
        
        if total_terms == 0:
            return 0
        
        # Count exact matches
        matches = 0
        for term in key_terms:
            if term in text_lower:
                matches += 1
        
        # Calculate percentage of terms that match
        return matches / total_terms
    
    def clean_and_extract_content(self, text: str, question: str, max_length: int = 350) -> str:
        """Extract and clean content with better sentence handling."""
        
        key_terms = self.extract_key_terms(question)
        
        # Clean up the text first
        text = re.sub(r'\n+', ' ', text)  # Replace multiple newlines with space
        text = re.sub(r'\s+', ' ', text)  # Replace multiple spaces with single space
        text = text.strip()
        
        # Find sections that contain our key terms
        paragraphs = text.split('. ')
        relevant_parts = []
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if len(paragraph) < 10:  # Skip very short fragments
                continue
                
            # Check if this paragraph is relevant
            relevance = self.calculate_relevance_score(paragraph, key_terms)
            if relevance > 0:
                # Clean up the paragraph
                if not paragraph.endswith('.'):
                    paragraph += '.'
                relevant_parts.append((relevance, paragraph))
        
        if not relevant_parts:
            # If no relevant parts found, return first part of text
            return text[:max_length] + ("..." if len(text) > max_length else "")
        
        # Sort by relevance and combine
        relevant_parts.sort(reverse=True, key=lambda x: x[0])
        
        result = ""
        for relevance, part in relevant_parts:
            if len(result + part + " ") <= max_length:
                result += part + " "
            else:
                # Try to fit part of the remaining content
                remaining_space = max_length - len(result) - 3
                if remaining_space > 50:
                    result += part[:remaining_space] + "..."
                break
        
        return result.strip()
    
    def ask(self, question: str) -> dict:
        """Ask a question and get an answer with sources."""
        if self.llm:
            if not self.qa_chain:
                self.setup_qa_chain()
            result = self.qa_chain({"query": question})
            return {
                "answer": result["result"],
                "sources": [doc.page_content[:150] + "..." for doc in result["source_documents"]]
            }
        else:
            return self.search_only(question)
    
    def search_only(self, question: str) -> dict:
        """Search for relevant documents with improved extraction."""
        print("🔍 Searching documents (clean extraction)...")
        
        # Get more documents to have better selection
        all_docs = self.vector_store.search(question, k=5)  # Use all available
        
        if not all_docs:
            return {
                "answer": "❌ No relevant documents found for your question.",
                "sources": []
            }
        
        # Extract key terms for filtering
        key_terms = self.extract_key_terms(question)
        
        # Score documents by relevance
        scored_docs = []
        for doc in all_docs:
            relevance_score = self.calculate_relevance_score(doc.page_content, key_terms)
            if relevance_score >= 0.3:  # Only include docs with at least 30% term match
                scored_docs.append((relevance_score, doc))
        
        # If no highly relevant docs, lower the threshold
        if not scored_docs:
            for doc in all_docs:
                relevance_score = self.calculate_relevance_score(doc.page_content, key_terms)
                if relevance_score > 0:
                    scored_docs.append((relevance_score, doc))
        
        # Sort by relevance and take top results
        scored_docs.sort(reverse=True, key=lambda x: x[0])
        top_docs = [doc for score, doc in scored_docs[:2]]  # Only top 2 most relevant
        
        if not top_docs:
            return {
                "answer": "❌ Could not find sufficiently relevant information.",
                "sources": [doc.page_content[:150] + "..." for doc in all_docs[:2]]
            }
        
        # Extract clean content from top documents
        focused_answers = []
        
        for i, doc in enumerate(top_docs):
            clean_content = self.clean_and_extract_content(doc.page_content, question)
            
            if len(clean_content.strip()) > 30:  # Only include substantial content
                focused_answers.append(f"**📄 Source {i + 1}:** {clean_content}")
        
        if not focused_answers:
            return {
                "answer": "❌ Could not extract clear information for your question.",
                "sources": [doc.page_content[:150] + "..." for doc in top_docs]
            }
        
        # Create final answer
        answer = "🎯 **Focused answers from your documents:**\n\n" + "\n\n".join(focused_answers)
        
        return {
            "answer": answer,
            "sources": [doc.page_content[:150] + "..." for doc in top_docs[:len(focused_answers)]]
        }
