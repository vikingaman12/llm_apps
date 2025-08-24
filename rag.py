import os
import getpass
from dotenv import load_dotenv
import json

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_community.document_loaders import PyPDFLoader

from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("Enter API key for OpenAI: ")

llm = init_chat_model("gpt-4o-mini", model_provider="openai")

embeddings_model = OpenAIEmbeddings(model="text-embedding-3-large")

file_path = "The_Alchemist.pdf"
loader = PyPDFLoader(file_path=file_path)

docs = loader.load()
# print(docs[20])


all_splits = []
for doc in docs:
    metadata = {
        "source":file_path, 
        "page_number":doc.metadata.get("page_label","Unknown"),
        # "content_text":doc.page_content
    }
    all_splits.append(Document(page_content=doc.page_content, metadata=metadata))

print()
print(type(all_splits))
# print(all_splits)

# Save metadata to a JSON file
# Convert Document objects to dictionaries before saving to JSON
json_data = [
    {
        "page_content": doc.page_content,
        "metadata": doc.metadata
    }
    for doc in all_splits
]
print(type(json_data))

# json_file_path = "The_Alchemist_1.json"
# with open(json_file_path, "w", encoding="utf-8") as json_file:
#     json.dump(json_data, json_file, ensure_ascii=False, indent=4)


# vector_store = FAISS.from_documents(all_splits, embeddings_model)
# print(f"\nvectorStore : \n{vector_store}")

index_folder = "faiss_indexes"
# vector_store.save_local(index_folder)

retrieval_vector_store = FAISS.load_local(index_folder,embeddings_model,allow_dangerous_deserialization=True)
query = input("enter your query: ").strip()


# retriever = retrieval_vector_store.as_retriever(search_kwargs={"k": 4})
retriever = retrieval_vector_store.similarity_search_with_relevance_scores(query,k=6)

# query = input("enter your query: ").strip()
print(f"\n\n{query}\n\n")
# retrieved_docs = retriever.invoke(query)
retrieved_docs = retriever
# print(retrieved_docs)



# print("retrieved documents with just similarity search:")
# for idx, doc in enumerate(retrieved_docs):
#     print(f"\nDocument {idx+1}:")
#     print(f"Source: {doc.metadata}")
#     print(f"Content: {doc.page_content}\n")

# Printing the documents in formatted output
print("retrieved documents with just similarity search with score:")
for idx, (doc, score) in enumerate(retrieved_docs, start=1):  # Unpacking the tuple
    print(f"\nDocument {idx}:")
    print(f"ID: {doc.id}")  # Print document ID
    print(f"Source: {doc.metadata['source']}, Page Number: {doc.metadata['page_number']}")
    print(f"Content: {doc.page_content}\n")
    print(f"Similarity Score: {score}\n")

def format_messages(retrieved_docs, query):
    # Unpack the (doc, score) tuples
    context = "\n\n".join(
        f"Source: {doc.metadata['source']}, Page Number: {doc.metadata['page_number']}\nContent: {doc.page_content}"
        for doc, _ in retrieved_docs  # Unpacking: doc = first element, _ = second (ignored)
    )

    messages = [
        SystemMessage(content=(
            "You are an assistant for question-answering tasks. "
            "Use the retrieved context to answer the question accurately. "
            "If the answer is not in the context, say 'I don't know'.\n\n"
            f"{context}"
        )),
        HumanMessage(content=query)
    ]
    
    return messages

print()
print(f"formatted_message is : \n\n{format_messages(retrieved_docs,query)}")

query_optimisation_template = (
    f"Improve the query: '{query}' by making it clearer, more precise, and easier to understand. "
    "Eliminate vagueness, correct any language inconsistencies, and optimize it for better retrieval results."
)


query_optimised = llm.invoke(query_optimisation_template)

print(f"query_optimised: {query_optimised}")

messages = format_messages(retrieved_docs, query_optimised.content)

response = llm.invoke(messages)
print(f"\n\nRaw response : {response}")

print(f"\n\nAI Response:\n\n{response.content}")



