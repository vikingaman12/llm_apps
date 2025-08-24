# rag_v2.py

import os
import getpass
import json
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader

# Load environment variables
load_dotenv()

# Get OpenAI API Key
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("Enter API key for OpenAI: ")

# Initialize LLM and embeddings model
llm = init_chat_model("gpt-4o-mini", model_provider="openai")
embeddings_model = OpenAIEmbeddings(model="text-embedding-3-large")

# FAISS index directory
index_folder = "faiss_indexes"

conversation_history = []  # Stores the last 10 Q&A pairs
conversation_summary = ""  # Stores the evolving summary

# Ask user whether to load an existing FAISS index or create a new one
if os.path.exists(index_folder) and os.path.isdir(index_folder):
    user_choice = input("Existing FAISS index found. Use it? (yes/no): ").strip().lower()
    
    if user_choice == "yes":
        try:
            # Load existing FAISS index
            retrieval_vector_store = FAISS.load_local(index_folder, embeddings_model, allow_dangerous_deserialization=True)
            print(f"FAISS index loaded successfully! Contains {retrieval_vector_store.index.ntotal} vectors.")
        except Exception as e:
            print(f"Error loading FAISS index: {e}")
            print("Proceeding with new FAISS index creation...")
            user_choice = "no"
    else:
        print("Creating a new FAISS index...")

# Create FAISS index if needed
if user_choice == "no":
    pdf_directory = "my_pdfs"
    # List to store all document splits
    all_splits = []

    # Iterate over all PDFs in the directory
    for filename in os.listdir(pdf_directory):
        if filename.endswith(".pdf"):
            file_path = os.path.join(pdf_directory, filename)

            # Load the PDF
            loader = PyPDFLoader(file_path)
            docs = loader.load()

            # Process each page of the PDF
            for doc in docs:
                metadata = {
                    "source": filename,  # Storing only filename instead of full path
                    "page_number": doc.metadata.get("page_label", "Unknown"),
                }
                all_splits.append(Document(page_content=doc.page_content, metadata=metadata))


        # Create FAISS index
    retrieval_vector_store = FAISS.from_documents(all_splits, embeddings_model)

    # Save FAISS index locally
    os.makedirs(index_folder, exist_ok=True)
    retrieval_vector_store.save_local(index_folder)
    print(f"FAISS index saved at {index_folder}. Contains {retrieval_vector_store.index.ntotal} vectors.")

# Query optimization function
def optimize_query(query):
    prompt = f"Improve this query: '{query}' to make it clearer and more precise for better retrieval."
    return llm.invoke(prompt).content

# Function to generate conversation summary
def generate_summary(history, previous_summary):
    if not history:
        return ""  # No history to summarize
    
    history_text = "\n\n".join([f"User: {h['user']}\nAssistant: {h['assistant']}" for h in history])
    
    summary_prompt = (
        f"Here is the conversation so far:\n\n{history_text}\n\n"
        "Provide a concise summary of the discussion so far."
    )

    if previous_summary:
        summary_prompt = (
            f"Previous Summary: {previous_summary}\n\n"
            f"Latest interaction:\n\n{history_text.splitlines()[-4:]}\n\n"
            "Update the summary based on this new interaction."
        )

    return llm.invoke(summary_prompt).content

# Function to format messages for the LLM
def format_messages(retrieved_docs, query):
    context_text = "\n\n".join(
        f"Source: {doc.metadata['source']}, Page: {doc.metadata['page_number']}\nContent: {doc.page_content}"
        for doc, _ in retrieved_docs
    )

    history_text = "\n\n".join([f"User: {h['user']}\nAssistant: {h['assistant']}" for h in conversation_history])
    print()
    print(f"\n\nhistory : {history_text}")

    final_message =  [
        SystemMessage(content=(
            "You are an intelligent AI assistant that provides helpful responses to user queries.\n"
            "Use the retrieved document context, previous conversation history, and conversation summary to give a relevant response.\n"
            "If the answer is not in the documents, rely on the history and summary.\n"
            "If unsure, say 'I don't know'.\n\n"
            f"Conversation Summary:\n{conversation_summary}\n\n"
            f"Conversation History:\n{history_text if history_text else 'No prior history'}\n\n"
            f"Retrieved Context:\n{context_text if context_text else 'No retrieved documents'}"
        )),
        HumanMessage(content=query)
    ]
    print(f"\n\nfinalmesaage : \n\n{final_message}")
    return final_message
    

# Continuous query-response loop
while True:
    query = input("\nAsk a question (or type 'exit' to quit): ").strip()
    if query.lower() == 'exit':
        print("Goodbye!")
        break

    # Optimize the user query
    optimized_query = optimize_query(query)
    print(f"\nOptimized Query: {optimized_query}")

    # Retrieve relevant documents
    retrieved_docs = retrieval_vector_store.similarity_search_with_relevance_scores(query, k=7)

    # Display retrieved documents
    print("\nRetrieved Documents with Similarity Scores:")
    for idx, (doc, score) in enumerate(retrieved_docs, start=1):
        print(f"\nDocument {idx}:")
        print(f"Source: {doc.metadata['source']}, Page: {doc.metadata['page_number']}")
        print(f"Content: {doc.page_content[:500]}...")  # Display first 500 chars
        print(f"Similarity Score: {score:.4f}\n")

    # Generate response from LLM
    messages = format_messages(retrieved_docs, query)
    response = llm.invoke(messages)

    print(f"\nAI: {response.content}")

    # Update conversation history (keep only last 10)
    conversation_history.append({"user": query, "assistant": response.content})
    conversation_history = conversation_history[-10:]

    # Update conversation summary
    conversation_summary = generate_summary(conversation_history, conversation_summary)

    print(f"\nUpdated Conversation Summary:\n{conversation_summary}")
