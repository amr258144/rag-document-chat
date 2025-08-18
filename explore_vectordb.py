"""Fixed ChromaDB explorer for current API version."""

import chromadb
import os

def interactive_explorer():
    """Interactive exploration of vector database."""
    
    if not os.path.exists("./chroma_db"):
        print("❌ ChromaDB not found. Run 'python main.py index' first.")
        return
    
    client = chromadb.PersistentClient(path="./chroma_db")
    collections = client.list_collections()
    
    if not collections:
        print("❌ No collections found!")
        return
    
    collection = collections[0]
    print(f"🗂️  Connected to collection: {collection.name}")
    print(f"📊 Total documents: {collection.count()}")
    
    while True:
        print("\n" + "="*50)
        print("🔍 Vector DB Explorer")
        print("="*50)
        print("1. Search for documents")
        print("2. Show random documents")
        print("3. Show all documents with IDs")
        print("4. Show chunk size statistics")
        print("5. Test specific queries")
        print("6. Exit")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == "1":
            query = input("Enter search query: ").strip()
            if query:
                try:
                    results = collection.query(
                        query_texts=[query],
                        n_results=5,
                        include=['documents', 'metadatas', 'distances']
                    )
                    
                    print(f"\n🔎 Results for: '{query}'")
                    for i, (doc, metadata, distance) in enumerate(zip(
                        results['documents'][0], 
                        results['metadatas'][0], 
                        results['distances'][0]
                    )):
                        print(f"\n--- Result {i+1} (Distance: {distance:.4f}, Similarity: {1-distance:.3f}) ---")
                        print(f"📄 Content ({len(doc)} chars): {doc[:300]}...")
                        print(f"🏷️  Metadata: {metadata}")
                except Exception as e:
                    print(f"❌ Search error: {e}")
        
        elif choice == "2":
            try:
                results = collection.get(
                    limit=5, 
                    include=['documents', 'metadatas']
                )
                print(f"\n📋 Random documents:")
                for i, (doc, metadata) in enumerate(zip(results['documents'], results['metadatas'])):
                    print(f"\n--- Document {i+1} ({len(doc)} chars) ---")
                    print(f"📄 Content: {doc[:250]}...")
                    print(f"🏷️  Metadata: {metadata}")
            except Exception as e:
                print(f"❌ Error getting documents: {e}")
        
        elif choice == "3":
            try:
                # Get all documents with their IDs
                results = collection.get(include=['documents', 'metadatas'])
                print(f"\n🆔 All documents ({len(results['documents'])} total):")
                
                for i, (doc, metadata) in enumerate(zip(results['documents'], results['metadatas'])):
                    print(f"\n--- Document {i+1} ---")
                    print(f"📄 Content ({len(doc)} chars): {doc[:150]}...")
                    print(f"🏷️  Metadata: {metadata}")
                    
                    if i >= 9:  # Show first 10
                        remaining = len(results['documents']) - 10
                        if remaining > 0:
                            print(f"\n... and {remaining} more documents")
                        break
                        
            except Exception as e:
                print(f"❌ Error: {e}")
        
        elif choice == "4":
            try:
                results = collection.get(include=['documents'])
                sizes = [len(doc) for doc in results['documents']]
                
                print(f"\n📊 Chunk Statistics:")
                print(f"   Total chunks: {len(sizes)}")
                print(f"   Average size: {sum(sizes)/len(sizes):.1f} characters")
                print(f"   Min size: {min(sizes)} characters")
                print(f"   Max size: {max(sizes)} characters")
                
                # Show size distribution
                tiny = sum(1 for s in sizes if s < 100)
                small = sum(1 for s in sizes if 100 <= s < 300)
                medium = sum(1 for s in sizes if 300 <= s < 500)
                large = sum(1 for s in sizes if s >= 500)
                
                print(f"\n📏 Size Distribution:")
                print(f"   Tiny chunks (<100 chars): {tiny}")
                print(f"   Small chunks (100-300 chars): {small}")
                print(f"   Medium chunks (300-500 chars): {medium}")
                print(f"   Large chunks (>=500 chars): {large}")
                
                # Show some examples of different sizes
                print(f"\n📋 Examples by size:")
                for doc in results['documents'][:10]:
                    size = len(doc)
                    category = "tiny" if size < 100 else "small" if size < 300 else "medium" if size < 500 else "large"
                    print(f"   {category.upper()} ({size} chars): {doc[:100]}...")
                    
            except Exception as e:
                print(f"❌ Error: {e}")
        
        elif choice == "5":
            # Test the specific queries that were problematic
            test_queries = [
                "What are Vector Databases?",
                "How does RAG work?",
                "vector databases",
                "rag process",
                "ChromaDB"
            ]
            
            print(f"\n🧪 Testing problematic queries:")
            
            for query in test_queries:
                print(f"\n{'='*40}")
                print(f"🔎 Testing: '{query}'")
                print('='*40)
                
                try:
                    results = collection.query(
                        query_texts=[query],
                        n_results=3,
                        include=['documents', 'metadatas', 'distances']
                    )
                    
                    for i, (doc, metadata, distance) in enumerate(zip(
                        results['documents'][0], 
                        results['metadatas'][0], 
                        results['distances'][0]
                    )):
                        print(f"\nResult {i+1} (Distance: {distance:.4f}):")
                        print(f"📄 {doc[:200]}...")
                        
                except Exception as e:
                    print(f"❌ Error testing '{query}': {e}")
        
        elif choice == "6":
            print("👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    interactive_explorer()
