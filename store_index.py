import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from pinecone import Pinecone
from pinecone import ServerlessSpec
from src.helper import load_pdf_files, filter_to_minimal_docs, text_split
from langchain_pinecone import PineconeVectorStore

load_dotenv()


PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY


pinecone_api_key = PINECONE_API_KEY

pc = Pinecone(api_key = pinecone_api_key)

extracted_data = load_pdf_files("data")
minimal_docs = filter_to_minimal_docs(extracted_data)
texts_chunks = text_split(minimal_docs)

embedding = OpenAIEmbeddings()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
pc = Pinecone(api_key = pinecone_api_key)

index_name = "medical-chatbot"


if not pc.has_index(index_name):
    pc.create_index(
        name = index_name,
        dimension=1536,
        metric = "cosine",
        spec = ServerlessSpec(cloud = "aws",region = "us-east-1")
        
    )

index = pc.Index(index_name)


# Upload documents in smaller batches to avoid size limit
batch_size = 100
total_chunks = len(texts_chunks)
print(f"Uploading {total_chunks} chunks in batches of {batch_size}...")

for i in range(0, total_chunks, batch_size):
    batch = texts_chunks[i:i + batch_size]
    print(f"Uploading batch {i // batch_size + 1}... ({len(batch)} chunks)")
    
    docsearch = PineconeVectorStore.from_documents(
        documents=batch,
        embedding=embedding,
        index_name=index_name
    )

print("✓ All documents successfully stored in Pinecone!")

print(extracted_data)