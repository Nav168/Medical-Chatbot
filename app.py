from flask import Flask, render_template, jsonify, request
from dotenv import load_dotenv

load_dotenv()

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
import os



app = Flask(__name__, template_folder='template')


PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY


system_prompt = (
    "You are an Medical-assistant for question-answering tasks."
    "Use the followign piece of retrieved context to answer "
    "the question. If you dont know the answer, say that you don't know."
    "Use ten sentence maximum, and keep the answer concise."
    "\n\n"
    "{context}"
)

embedding = OpenAIEmbeddings()

index_name = 'medical-chatbot'

    
docsearch = PineconeVectorStore.from_existing_index(
    
    embedding=embedding,
    index_name=index_name
)

retriever = docsearch.as_retriever(search_type = "similarity", search_kwargs = {"k":3 })
chatModel = ChatOpenAI()

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(chatModel, prompt)
rag_chain = create_retrieval_chain(retriever,question_answer_chain)

@app.route("/")
def index():
    return render_template('chat.html')


@app.route("/get",methods = ["GET","POST"])
def chat():
    msg = request.form["msg"]
    input = msg
    print(input)
    response = rag_chain.invoke({"input":msg})
    print("Response: ",response["answer"])
    return str(response["answer"])

if __name__ == '__main__':
    app.run(host="0.0.0.0",port = 8080, debug = True)