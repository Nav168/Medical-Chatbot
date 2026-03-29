# Medical Chatbot

An intelligent medical question-answering chatbot powered by LangChain, OpenAI, and Pinecone. This system uses advanced retrieval-augmented generation (RAG) to provide accurate medical information based on a curated knowledge base.

## Features

- **PDF Document Processing**: Automatically extracts and processes medical PDF documents from the `data/` directory
- **Intelligent Document Chunking**: Uses RecursiveCharacterTextSplitter to break down documents into optimized chunks (500 chars with 20 char overlap)
- **Vector Embeddings**: Leverages OpenAI embeddings to create semantic representations of medical content
- **Semantic Search**: Uses Pinecone vector database for fast, accurate similarity-based document retrieval
- **RAG (Retrieval-Augmented Generation)**: Combines document retrieval with GPT-powered question answering for accurate, contextual responses
- **Web Interface**: Flask-based REST API with HTML frontend for easy user interaction
- **Multi-turn Conversations**: Handles medical queries with context awareness

## Tech Stack

- **Backend Framework**: Flask
- **LLM & Embeddings**: OpenAI (GPT, Embeddings)
- **Vector Database**: Pinecone
- **Document Processing**: LangChain, PyPDF
- **Text Splitting**: LangChain Text Splitters
- **Environment Management**: python-dotenv

## Project Structure

```
Medical-Chatbot/
├── app.py                 # Flask application and API endpoints
├── store_index.py         # Script to load, process, and index documents to Pinecone
├── requirements.txt       # Python dependencies
├── src/
│   ├── __init__.py
│   ├── helper.py         # Helper functions for PDF loading and text processing
│   └── prompt.py         # System prompt for the chatbot
├── template/
│   └── chat.html         # Web interface for user interaction
├── static/               # CSS and JavaScript assets
├── data/                 # Directory for medical PDF documents
└── research/
    └── trails.ipynb      # Jupyter notebook for experimentation and development
```

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Medical-Chatbot
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   Create a `.env` file in the root directory:
   ```
   PINECONE_API_KEY=your_pinecone_api_key
   OPENAI_API_KEY=your_openai_api_key
   ```

5. **Add medical documents**
   - Place your medical PDF files in the `data/` directory

6. **Index documents to Pinecone**
   ```bash
   python store_index.py
   ```

7. **Run the chatbot**
   ```bash
   python app.py
   ```
   Access the chatbot at `http://localhost:8080`

## Usage

### Web Interface
- Open the web interface at `http://localhost:8080`
- Type your medical questions in the chat box
- The chatbot retrieves relevant documents and provides accurate answers

### API Endpoint
- **GET/POST** `/get` - Submit a medical query
  - Parameters: `msg` (question text)
  - Returns: JSON with the chatbot's answer

## How It Works

1. **Document Processing**: PDFs are loaded and split into chunks using `load_pdf_files()` and `text_split()`
2. **Embedding**: Each chunk is converted to embeddings using OpenAI's embedding model
3. **Vector Storage**: Embeddings are stored in Pinecone with metadata for retrieval
4. **Query Processing**: User queries are embedded and compared against stored vectors
5. **RAG Chain**: Top 3 similar documents are retrieved and passed to GPT with context
6. **Response Generation**: GPT generates a concise, medical-accurate response

## Key Functionalities

- **Medical Knowledge Retrieval**: Searches through embedded medical documents
- **Context-Aware Responses**: Provides answers based on actual medical content
- **Concise Answers**: Limited to 10 sentences for clarity
- **Error Handling**: Gracefully handles unknown queries
- **Batch Processing**: Efficiently processes large document sets

## Dependencies

- langchain (1.2.13)
- langchain-openai (1.1.12)
- langchain-pinecone (0.2.13)
- flask (3.1.3)
- pypdf (6.9.2)
- python-dotenv (1.2.2)
- pinecone-client (6.0.0)

## License

See LICENSE file for details

## Author

Naveen Sharma