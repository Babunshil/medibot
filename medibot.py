
import os
import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="MediBot",
    page_icon="🩺",
    layout="centered"
)

DB_FAISS_PATH = "vectorstore/db_faiss"
MODEL_NAME = "openai/gpt-oss-120b"

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: white;
    }

    .block-container {
        max-width: 850px;
        padding-top: 2rem;
        padding-bottom: 7rem;
    }

    h1 {
        text-align: center;
        font-size: 32px;
        margin-bottom: 30px;
    }

    [data-testid="stChatMessage"] {
        border-radius: 12px;
        padding: 15px;
        margin-bottom: 15px;
    }

    [data-testid="stChatInput"] {
        border-radius: 12px;
    }

    .stCaption {
        color: #9ca3af;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD VECTOR DATABASE ----------------

@st.cache_resource
def get_vectorstore():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        DB_FAISS_PATH,
        embedding_model,
        allow_dangerous_deserialization=True
    )

    return db

# ---------------- CUSTOM PROMPT ----------------

CUSTOM_PROMPT_TEMPLATE = """
You are MediBot, a medical information assistant.

Answer the user's question using ONLY the information
provided in the context.

If the answer is not available in the context,
say that you don't know based on the available information.

Do not invent medical facts or treatment recommendations.

Provide clear and easy-to-understand explanations.

Remind users that medical information is not a substitute
for professional medical advice.

Context:
{context}

Question:
{question}

Start the answer directly.
"""

def set_custom_prompt():

    return PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

# ---------------- CREATE QA CHAIN ----------------

@st.cache_resource
def get_qa_chain():

    vectorstore = get_vectorstore()

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")

    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=0.2,
        max_tokens=512,
        api_key=api_key
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(
            search_kwargs={"k": 3}
        ),
        return_source_documents=True,
        chain_type_kwargs={
            "prompt": set_custom_prompt()
        }
    )

    return qa_chain

# ---------------- MAIN UI ----------------

st.title("🩺 MediBot")

# Initialize chat history
if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi, I am MediBot! How can I help you?"
        }
    ]

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display source documents
        if message.get("sources"):

            with st.expander("📚 View Source Documents"):

                for i, doc in enumerate(message["sources"], 1):

                    st.markdown(f"**Source {i}**")

                    st.caption(
                        f"Page: {doc.metadata.get('page', 'Unknown')}"
                    )

                    st.write(doc.page_content)

                    st.divider()

# ---------------- USER INPUT ----------------

user_query = st.chat_input("Write your question here...")

# ---------------- GENERATE ANSWER ----------------

if user_query:

    # Save and display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })

    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate MediBot response
    with st.chat_message("assistant"):

        with st.spinner("MediBot is thinking..."):

            try:

                qa_chain = get_qa_chain()

                response = qa_chain.invoke({
                    "query": user_query
                })

                answer = response["result"]
                sources = response["source_documents"]

                st.markdown(answer)

                # Show source documents
                with st.expander("📚 View Source Documents"):

                    for i, doc in enumerate(sources, 1):

                        st.markdown(f"**Source {i}**")

                        st.caption(
                            f"Page: {doc.metadata.get('page', 'Unknown')}"
                        )

                        st.write(doc.page_content)

                        st.divider()

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(f"Error: {str(e)}")