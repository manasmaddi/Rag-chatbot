import os
import streamlit as st
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_community.document_loaders.word_document import Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# --- Configuration ---
# Load environment variables from .env file (for GOOGLE_API_KEY)
load_dotenv()

# Configure the Google Generative AI API with your key
try:
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
except KeyError:
    st.error("Error: GOOGLE_API_KEY not found in .env file.")
    st.info("Please create a .env file in the project root with GOOGLE_API_KEY=YOUR_API_KEY")
    st.stop() # Stop the Streamlit app if API key is not set

# Define paths
DATA_PATH = "./data"
CHROMA_DB_PATH = "./chroma_db"

# --- Cached Functions for Efficient Streamlit Execution ---
# @st.cache_resource ensures these functions run only once across Streamlit reruns
# This is crucial for performance, as loading models/DBs is expensive.

@st.cache_resource
def load_and_process_documents(data_path, chroma_db_path):
    """
    Loads documents, splits them into chunks, creates embeddings,
    and persists them in a ChromaDB vector store.
    This function will only run once due to st.cache_resource.
    """
    st.spinner("Building knowledge base... This may take a moment.")
    
    # 1. Load documents
    st.write("Loading documents...")
    all_documents = []
    file_loaders = {
        ".txt": TextLoader,
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
    }

    for ext, loader_class in file_loaders.items():
        loader = DirectoryLoader(data_path, glob=f"**/*{ext}", loader_cls=loader_class)
        try:
            loaded_docs = loader.load()
            all_documents.extend(loaded_docs)
            st.write(f"  Found {len(loaded_docs)} {ext} documents.")
        except Exception as e:
            st.warning(f"  Warning: Could not load {ext} files. Error: {e}")
            st.info(f"  Ensure you have the necessary libraries installed (e.g., pypdf for PDFs, python-docx for DOCX).")

    if not all_documents:
        st.error("No documents found in the 'data/' directory. Please add some files to proceed.")
        st.stop() # Stop the app if no documents are found

    # 2. Split documents into chunks
    st.write("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(all_documents)
    st.write(f"Total chunks created: {len(chunks)}")

    # 3. Create embeddings and persist to vector store
    st.write("Creating embeddings and persisting to vector store (this might take a while)...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    # Check if DB already exists and load it, otherwise create it
    if os.path.exists(chroma_db_path) and os.listdir(chroma_db_path):
        st.write("Loading existing vector store.")
        vector_store = Chroma(
            persist_directory=chroma_db_path,
            embedding_function=embeddings
        )
    else:
        st.write("Creating new vector store.")
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=chroma_db_path
        )
        # In newer Chroma versions, persist() is often automatic, but calling it doesn't hurt.
        vector_store.persist() 
    
    st.success(f"Knowledge base ready in: {chroma_db_path}")
    return vector_store, embeddings

@st.cache_resource
def initialize_llm():
    """Initializes and caches the Large Language Model."""
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.0)
    st.success("Large Language Model (Gemini 2.0 Flash) initialized.")
    return llm

# --- Main Streamlit Application Logic ---

def main():
    st.title("💬 AI-Powered RAG Chatbot")
    st.caption("Ask questions about your custom documents!")

    # Load/Process knowledge base and LLM (cached)
    with st.spinner("Initializing chatbot components..."):
        vector_store, embeddings_model = load_and_process_documents(DATA_PATH, CHROMA_DB_PATH)
        llm = initialize_llm()

    # Initialize chat history in session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input from user
    if user_query := st.chat_input("Ask your question here..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # 1. Retrieve relevant documents
                # We retrieve documents first, then pass them to the RAG chain
                retrieved_docs = vector_store.similarity_search(user_query, k=3)
                
                # Format retrieved documents for the LLM prompt
                context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)

                # 2. Setup RAG chain (prompt, LLM, output parser)
                prompt = ChatPromptTemplate.from_template("""
                Answer the user's question based ONLY on the provided context.
                If the answer cannot be found in the context, politely state that you don't have enough information.
                Do not make up information.

                Context: {context}

                Question: {question}
                """)

                # LangChain Expression Language (LCEL) chain
                rag_chain = (
                    {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
                    | prompt
                    | llm
                    | StrOutputParser()
                )
                
                # 3. Invoke the RAG chain to get the response
                # Pass the formatted context and the original user query
                response = rag_chain.invoke({"context": context_text, "question": user_query})
                
                st.markdown(response)
                # Add assistant message to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})

# Run the main Streamlit application
if __name__ == "__main__":
    main()

