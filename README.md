# MediBot -- AI Medical Information Assistant

MediBot is a simple medical information chatbot built with
**Retrieval-Augmented Generation (RAG)**. It searches a medical PDF
knowledge base and uses a Groq-hosted language model to generate answers
grounded in the retrieved content.

The project uses Python, LangChain, Hugging Face embeddings, FAISS,
Groq, and Streamlit.

> **Disclaimer:** MediBot is an educational information assistant. It
> does not provide medical diagnosis or replace advice, diagnosis, or
> treatment from a qualified healthcare professional. Its answers are
> limited by the content and quality of the documents in its knowledge
> base.

## Features

-   Loads medical information from PDF documents.
-   Splits document text into smaller chunks.
-   Converts chunks into vector embeddings.
-   Stores and searches embeddings using FAISS.
-   Uses a Groq-hosted LLM to answer questions using retrieved context.
-   Displays a simple Streamlit chat interface.
-   Shows source excerpts and page numbers for retrieved documents.

## Tech Stack

-   **Python** -- application language
-   **Streamlit** -- chat interface
-   **LangChain** -- RAG workflow
-   **Hugging Face Sentence Transformers** -- text embeddings
-   **FAISS** -- vector storage and similarity search
-   **Groq** -- hosted language model
-   **PyPDF** -- PDF document loading

## Project Structure

``` text
medibot/
│
├── app.py                       # Streamlit chatbot interface
├── create_vector_db.py          # Loads PDFs and creates the FAISS database
├── create_memory_with_llm.py    # Command-line RAG testing script
├── requirements.txt             # Python dependencies
├── .env                         # API key (create this yourself)
│
├── data/
│   └── medical_pdfs/
│       └── medical_book.pdf     # Add your medical PDF here
│
└── vectorstore/
    └── db_faiss/                # Generated FAISS database
```

Your actual PDF filename and folder can differ. Make sure the
`DATA_PATH` in `create_vector_db.py` points to the folder containing
your PDF files.

## Setup

### 1. Clone or download the project

Open a terminal in the project folder.

### 2. Create a virtual environment

``` bash
python -m venv venv
```

Activate it:

**Windows PowerShell**

``` powershell
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

``` cmd
venv\Scripts\activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Create a file named `.env` in the project root:

``` env
GROQ_API_KEY=your_groq_api_key
```

Get an API key from the [Groq Console](https://console.groq.com/keys).

Keep your API key private. Do not commit `.env` to a public repository.

## Build the FAISS Vector Database

1.  Put your medical PDF file(s) inside the folder configured by
    `DATA_PATH` in `create_vector_db.py`.
2.  Check that `DATA_PATH` points to the correct folder. For example:

``` python
DATA_PATH = "data/medical_pdfs/"
```

3.  Run:

``` bash
python create_vector_db.py
```

The script loads the PDFs, splits their text into chunks, creates
embeddings using `sentence-transformers/all-MiniLM-L6-v2`, and saves the
FAISS database to:

``` text
vectorstore/db_faiss/
```

Run this script again whenever you add or replace source PDFs, change
chunking settings, or change the embedding model.

## Run the Streamlit Chatbot

After the FAISS database has been created, run:

``` bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in
your browser to chat with MediBot.

## Run the Command-Line Version

You can also test the RAG pipeline in the terminal:

``` bash
python create_memory_with_llm.py
```

Enter a question when prompted. The script prints the generated answer
and the retrieved source documents.

## How It Works

``` text
Medical PDF
    |
    v
PDF Loading
    |
    v
Text Chunking
    |
    v
Hugging Face Embeddings
    |
    v
FAISS Vector Database
    |
    v
User Question
    |
    v
Question Embedding and Similarity Search
    |
    v
Relevant Document Chunks
    |
    v
Groq LLM + Retrieved Context
    |
    v
Answer with Source Documents
```

## Important Notes

-   The embedding model used to load the FAISS database must match the
    model used to create it.
-   The Groq model name configured in the Python scripts must be
    available to your Groq account.
-   The first embedding-model use may download model files and therefore
    requires an internet connection.
-   `allow_dangerous_deserialization=True` is used when loading the
    locally generated FAISS index. Only load a database you created
    yourself or otherwise trust.
-   The quality of answers depends on the source PDFs and the relevance
    of the retrieved chunks.
-   Medical documents can become outdated. Do not rely on MediBot for
    urgent symptoms, diagnosis, or treatment decisions.

## Future Improvements

-   Improve retrieval relevance with similarity score filtering.
-   Add conversation-aware question handling.
-   Support multiple medical documents and document management.
-   Improve source citations and answer evaluation.
-   Add tests for retrieval quality and unsupported questions.

------------------------------------------------------------------------

**MediBot -- Medical Knowledge Assistant**
