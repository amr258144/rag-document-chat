"""RAG engine with focused answer extraction."""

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
    
    def extract_relevant_content(self, text: str, question: str, max_length: int = 300) -> str:
        """Extract most relevant content from text based on question."""
        
        # Extract key terms from question
        question_lower = question.lower()
        
        # Remove common stop words and extract meaningful terms
        stop_words = {'what', 'how', 'why', 'when', 'where', 'who', 'is', 'are', 'the', 'a', 'an', 'and', 'or', 'but'}
        question_words = [word for word in re.findall(r'\b\w+\b', question_lower) 
                         if word not in stop_words and len(word) > 2]
        
        # Split text into sentences
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        
        if not sentences:
            return text[:max_length] + "..." if len(text) > max_length else text
        
        # Score sentences based on keyword matches
        scored_sentences = []
        for sentence in sentences:
            sentence_lower = sentence.lower()
            score = 0
            
            # Count keyword matches
            for word in question_words:
                if word in sentence_lower:
                    score += 1
            
            # Bonus for exact phrase matches
            if len(question_words) > 1:
                for i in range(len(question_words) - 1):
                    phrase = f"{question_words[i]} {question_words[i+1]}"
                    if phrase in sentence_lower:
                        score += 2
            
            if score > 0:
                scored_sentences.append((score, sentence))
        
        if not scored_sentences:
            # If no keyword matches, return first few sentences
            result = '. '.join(sentences[:2])
            return result[:max_length] + "..." if len(result) > max_length else result
        
        # Sort by score and build response
        scored_sentences.sort(reverse=True, key=lambda x: x[0])
        
        result = ""
        for score, sentence in scored_sentences:
            if len(result + sentence) <= max_length:
                result += sentence + ". "
            else:
                break
        
        return result.strip() if result else text[:max_length] + "..."
    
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
        """Search for relevant documents with focused content extraction."""
        print("🔍 Searching documents (focused extraction)...")
        relevant_docs = self.vector_store.search(question, k=5)  # Get more docs for better selection
        
        if not relevant_docs:
            return {
                "answer": "❌ No relevant documents found for your question.",
                "sources": []
            }
        
        # Extract focused content from each document
        focused_answers = []
        seen_content = set()  # Avoid duplicates
        
        for i, doc in enumerate(relevant_docs):
            relevant_excerpt = self.extract_relevant_content(doc.page_content, question)
            
            # Skip if we've seen very similar content
            excerpt_key = relevant_excerpt[:100].lower()
            if excerpt_key not in seen_content:
                seen_content.add(excerpt_key)
                focused_answers.append(f"**📄 Source {len(focused_answers) + 1}:** {relevant_excerpt}")
        
        if not focused_answers:
            return {
                "answer": "❌ Could not extract relevant information for your question.",
                "sources": [doc.page_content[:150] + "..." for doc in relevant_docs[:3]]
            }
        
        # Combine focused answers
        answer = "🎯 **Focused answers from your documents:**\n\n" + "\n\n".join(focused_answers[:3])
        
        return {
            "answer": answer,
            "sources": [doc.page_content[:150] + "..." for doc in relevant_docs[:len(focused_answers)]]
        }
