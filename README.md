# 🤖 RAG Document Chat

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-green.svg)](https://www.trychroma.com/)

A powerful yet simple RAG (Retrieval-Augmented Generation) system that lets you chat with your documents using AI! Ask questions about your PDFs and text files and get intelligent answers with source citations.

## ✨ Features

- 📄 **Multi-format Support** - PDF and text documents
- 🔍 **Smart Search** - Vector similarity search using ChromaDB
- 🤖 **AI-Powered Q&A** - Intelligent answers with source citations
- 💬 **Interactive Chat** - Beautiful CLI interface with Rich formatting
- 🆓 **Free Option** - Works with local embeddings (no API keys required)
- ⚡ **OpenAI Integration** - Optional premium features with OpenAI API
- 🔒 **Privacy-First** - All data stays local by default

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone and setup:**
   ```bash
   git clone <your-repo-url>
   cd rag-document-chat
   
   # Create virtual environment
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   
   # Install dependencies
   pip install -r requirements.txt
   ```

2. **Add your documents:**
   ```bash
   # Put your documents in the data folder
   cp your_document.pdf data/
   cp your_notes.txt data/
   ```

3. **Index your documents:**
   ```bash
   python main.py index
   ```

4. **Start chatting:**
   ```bash
   python main.py chat
   ```

## 📖 Usage Guide

### 🔍 Indexing Documents

```bash
# Basic indexing (uses free local embeddings)
python main.py index

# Index from custom directory
python main.py index --directory /path/to/your/docs

# Use OpenAI embeddings for better quality (requires API key)
python main.py index --use-openai --directory ./data
```

**Supported file types:**
- `.pdf` - PDF documents
- `.txt` - Plain text files

### 💬 Chatting with Documents

```bash
# Start chat with local models (free)
python main.py chat

# Use OpenAI for better responses (requires API key)
python main.py chat --use-openai
```

**Example conversation:**
```
Your question: What is the main topic of the document?
🤖 Answer: The document discusses RAG (Retrieval-Augmented Generation)...

Sources:
1. RAG is a powerful technique that combines the strengths...
2. Vector databases are specialized databases designed...
```

### ⚙️ Configuration

Create a `.env` file for optional OpenAI integration:

```bash
# Copy the example file
cp .env.example .env

# Edit with your API key
OPENAI_API_KEY=sk-your-openai-api-key-here
```

## 🏗️ How It Works

1. **Document Loading** - Loads PDF/text files and splits them into chunks
2. **Embedding** - Converts text chunks to vector embeddings using sentence-transformers
3. **Vector Storage** - Stores embeddings in ChromaDB for fast similarity search
4. **Retrieval** - Finds relevant chunks based on your question using cosine similarity
5. **Generation** - Uses LLM to generate answer based on retrieved context

## 📁 Project Structure

```
rag-document-chat/
├── src/
│   ├── document_loader.py    # Document loading and chunking
│   ├── vector_store.py       # Vector database management
│   ├── rag_engine.py         # RAG logic and QA chain
│   └── cli.py               # Command-line interface
├── data/                    # Your documents go here
│   └── sample_document.txt  # Example document
├── chroma_db/              # Vector database storage (auto-created)
├── venv/                   # Virtual environment
├── main.py                 # Entry point
├── requirements.txt        # Dependencies
├── .env.example           # Environment variables template
├── .gitignore            # Git ignore file
└── README.md             # This file
```

## 🛠️ Technical Details

### Dependencies
- **LangChain** - RAG framework and document processing
- **ChromaDB** - Vector database for similarity search
- **sentence-transformers** - Local embeddings (free)
- **PyPDF** - PDF document processing
- **Streamlit** - Web interface (optional)
- **Rich** - Beautiful CLI formatting
- **Click** - Command-line interface framework

### Embedding Models
- **Local (Free)**: `sentence-transformers/all-MiniLM-L6-v2`
- **OpenAI (Paid)**: `text-embedding-ada-002`

### LLM Options
- **OpenAI**: GPT-3.5-turbo (requires API key)
- **Local**: Coming soon (Ollama integration planned)

## 🔧 Advanced Usage

### Custom Chunking Strategy
```python
# Modify in src/document_loader.py
loader = DocumentLoader(
    chunk_size=500,      # Smaller chunks for more precise retrieval
    chunk_overlap=50     # Overlap between chunks
)
```

### Different Vector Stores
```python
# Easy to swap ChromaDB for other vector stores
# Pinecone, Weaviate, FAISS support coming soon
```

## 🧪 Example Questions to Try

With the sample document, try asking:
- "What is RAG and how does it work?"
- "What are the benefits of using RAG?"
- "Which vector databases are mentioned?"
- "How does document indexing work in RAG?"
- "What are the main applications of RAG?"

## 🚧 Roadmap

### Upcoming Features
- [ ] **Web Interface** - Streamlit-based web UI
- [ ] **More File Types** - Word docs, HTML, Markdown
- [ ] **Local LLMs** - Ollama integration for complete privacy
- [ ] **Conversation Memory** - Multi-turn conversations
- [ ] **Advanced Chunking** - Semantic chunking strategies
- [ ] **Multiple Vector Stores** - Pinecone, Weaviate support
- [ ] **Batch Processing** - Process multiple documents at once
- [ ] **API Server** - REST API for integration
- [ ] **Docker Support** - Easy deployment

### Performance Improvements
- [ ] **Async Processing** - Faster document indexing
- [ ] **Caching** - Cache embeddings and responses
- [ ] **Streaming** - Stream responses for better UX

## 🤝 Contributing

Contributions are welcome! Here's how to get started:

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Make your changes**
4. **Add tests** if applicable
5. **Commit your changes**: `git commit -m 'Add amazing feature'`
6. **Push to the branch**: `git push origin feature/amazing-feature`
7. **Open a Pull Request**

### Development Setup
```bash
# Clone your fork
git clone https://github.com/yourusername/rag-document-chat.git
cd rag-document-chat

# Install development dependencies
pip install -r requirements.txt
pip install pytest black flake8

# Run tests
pytest tests/

# Format code
black src/
```

## 🐛 Troubleshooting

### Common Issues

**Q: "No module named 'src'" error**
```bash
# Make sure you're in the project root directory
# and have activated the virtual environment
source venv/bin/activate
```

**Q: "Vector store not found" error**
```bash
# Run the index command first
python main.py index
```

**Q: "OpenAI API key not found" warning**
```bash
# This is normal if you're using free local embeddings
# Add OPENAI_API_KEY to .env file for better results
```

**Q: ChromaDB permission errors**
```bash
# Delete the chroma_db folder and re-index
rm -rf chroma_db/
python main.py index
```

### Performance Tips
- **Chunk Size**: Smaller chunks (500-800) for precise answers, larger chunks (1000-1500) for context
- **Overlap**: 10-20% overlap between chunks works well
- **Document Quality**: Clean, well-formatted documents work best
- **Question Style**: Specific questions get better answers than vague ones

## 📚 Learning Resources

### RAG & Vector Databases
- [LangChain Documentation](https://python.langchain.com/docs/get_started/introduction.html)
- [ChromaDB Getting Started](https://docs.trychroma.com/getting-started)
- [Understanding Vector Embeddings](https://www.pinecone.io/learn/vector-embeddings/)

### Related Projects
- [LangChain](https://github.com/hwchase17/langchain) - RAG framework
- [ChromaDB](https://github.com/chroma-core/chroma) - Vector database
- [sentence-transformers](https://github.com/UKPLab/sentence-transformers) - Embeddings

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **LangChain** team for the amazing RAG framework
- **ChromaDB** for the excellent vector database
- **Hugging Face** for free embedding models
- **OpenAI** for powerful language models

## 📞 Support

- 🐛 **Bug Reports**: [Open an issue](https://github.com/yourusername/rag-document-chat/issues)
- 💡 **Feature Requests**: [Start a discussion](https://github.com/yourusername/rag-document-chat/discussions)
- 📧 **Email**: your.email@example.com

---

⭐ **Star this repo** if you find it helpful!

Made with ❤️ by [Ammar](https://github.com/amr258144)