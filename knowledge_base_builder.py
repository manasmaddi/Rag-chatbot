import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_community.document_loaders.word_document import Docx2txtLoader # Specific import for Docx
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
import google.generativeai as genai # api key 

load_dotenv()

try:
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
except Exception:
    print("Error: GOOGLE_API_KEY not found in .env file.")
    print("Please create a .env file in the project root with GOOGLE_API_KEY=YOUR_API_KEY")
    exit() # Exit if API key is not set, as we cannot proceed

DATA_PATH = "./data"
CHROMA_DB_PATH = "./chroma_db"

# --- 1. Document Loading ---
def load_documents(data_path):
    #loads documents 
    print(f"Loading documents from: {data_path}")
    all_documents = []

    # Define a dictionary mapping file extensions to their respective loaders
    # Note: Docx2txtLoader handles .docx files
    file_loaders = {
        ".txt": TextLoader,
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader, # Use Docx2txtLoader for .docx files
    }

    # Iterate through defined loaders and load documents
    for ext, loader_class in file_loaders.items():
        # Using glob=f"**/*{ext}" makes it search recursively in subdirectories as well
        # If you only want files directly in 'data/', use glob=f"*{ext}"
        loader = DirectoryLoader(data_path, glob=f"**/*{ext}", loader_cls=loader_class)
        try:
            loaded_docs = loader.load()
            all_documents.extend(loaded_docs)
            print(f"  Found {len(loaded_docs)} {ext} documents.")
        except Exception as e:
            print(f"  Warning: Could not load {ext} files. Error: {e}")
            print(f"  Ensure you have the necessary libraries installed (e.g., pypdf for PDFs, python-docx for DOCX).")

    print(f"\nTotal documents loaded: {len(all_documents)}")
    if not all_documents:
        print("No documents found. Please ensure files are in the 'data/' directory.")
    return all_documents

# --- 2. Document Chunking ---
def split_documents(documents):
    """
    Splits the loaded documents into smaller, overlapping chunks.
    """
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")

    # Optional: Print content of first few chunks to verify
    if chunks:
        print("\n--- Sample Chunks (first 3) ---")
        for i, chunk in enumerate(chunks[:3]):
            print(f"Chunk {i+1} (Source: {chunk.metadata.get('source', 'N/A')}, Page: {chunk.metadata.get('page', 'N/A')}):")
            print(chunk.page_content[:300] + "...") # Print first 300 characters of chunk
            print("-" * 30)
    return chunks

# --- 3. Embedding Generation & Vector Store Persistence ---
def create_vector_store(chunks, db_path):
    """
    Generates embeddings for the document chunks and persists them in a ChromaDB vector store.
    """
    print("Creating embeddings and persisting to vector store...")
    # Initialize the Google Generative AI Embeddings model
    # This model converts text into numerical vectors (embeddings)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    # Create a ChromaDB vector store from the document chunks and embeddings
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_path
    )
    # This line explicitly saves the database to disk
    vector_store.persist()
    print(f"Vector store created and saved to: {db_path}")
    return vector_store

# --- Main Execution ---
if __name__ == "__main__":
    # 1. Load documents
    raw_documents = load_documents(DATA_PATH)

    if raw_documents:
        # 2. Split documents into chunks
        document_chunks = split_documents(raw_documents)

        # 3. Create and persist the vector store
        # This step will take some time depending on the number of chunks
        vector_db = create_vector_store(document_chunks, CHROMA_DB_PATH)
        print("\nKnowledge base build process completed successfully!")
    else:
        print("No documents loaded. Knowledge base build process aborted.")

