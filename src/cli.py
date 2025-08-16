"""Command-line interface for RAG document chat."""

import click
import os
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from dotenv import load_dotenv

from src.document_loader import DocumentLoader
from src.vector_store import VectorStore
from src.rag_engine import RAGEngine

# Load environment variables
load_dotenv()

console = Console()


@click.group()
def cli():
    """RAG Document Chat - Ask questions about your documents!"""
    pass


@cli.command()
@click.option('--directory', '-d', default='./data', help='Directory containing documents')
@click.option('--use-openai', is_flag=True, help='Use OpenAI embeddings (requires API key)')
def index(directory, use_openai):
    """Index documents for searching."""
    
    if not os.path.exists(directory):
        console.print(f"[red]Directory {directory} does not exist![/red]")
        return
    
    console.print(f"[blue]Loading documents from {directory}...[/blue]")
    
    # Load documents
    loader = DocumentLoader()
    documents = loader.load_directory(directory)
    
    if not documents:
        console.print("[red]No supported documents found! Add .pdf or .txt files.[/red]")
        return
    
    console.print(f"[green]Loaded {len(documents)} document chunks[/green]")
    
    # Create vector store
    vector_store = VectorStore(use_openai=use_openai)
    vector_store.create_vectorstore(documents)
    
    console.print("[green]✅ Documents indexed successfully![/green]")


@cli.command()
@click.option('--use-openai', is_flag=True, help='Use OpenAI for LLM (requires API key)')
def chat(use_openai):
    """Start interactive chat with your documents."""
    
    # Load vector store
    vector_store = VectorStore(use_openai=use_openai)
    if not vector_store.load_vectorstore():
        console.print("[red]No indexed documents found! Run 'index' command first.[/red]")
        return
    
    # Initialize RAG engine
    try:
        rag_engine = RAGEngine(vector_store, use_openai=use_openai)
        console.print("[green]✅ RAG engine initialized![/green]")
    except Exception as e:
        console.print(f"[red]Error initializing RAG engine: {e}[/red]")
        return
    
    console.print("\n" + "="*50)
    console.print("[bold blue]RAG Document Chat[/bold blue]")
    console.print("Ask questions about your documents!")
    console.print("Type 'quit' to exit")
    console.print("="*50 + "\n")
    
    while True:
        question = Prompt.ask("\n[bold green]Your question[/bold green]")
        
        if question.lower() in ['quit', 'exit', 'q']:
            console.print("[yellow]Goodbye![/yellow]")
            break
        
        try:
            console.print("[blue]Thinking...[/blue]")
            result = rag_engine.ask(question)
            
            # Display answer
            console.print(Panel(
                result["answer"],
                title="[bold green]Answer[/bold green]",
                border_style="green"
            ))
            
            # Display sources
            if result["sources"]:
                console.print("\n[bold blue]Sources:[/bold blue]")
                for i, source in enumerate(result["sources"], 1):
                    console.print(f"[dim]{i}. {source}[/dim]")
        
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


if __name__ == '__main__':
    cli()
