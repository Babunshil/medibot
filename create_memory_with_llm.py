
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")

# Step 1: Setup LLM using Groq
MODEL_NAME = "openai/gpt-oss-120b"

def load_llm():
    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=0.2,
        max_tokens=512,
        api_key=GROQ_API_KEY
    )

    return llm

# Step 2: Custom prompt
CUSTOM_PROMPT_TEMPLATE = """
You are Medibot, a medical information assistant.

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

def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(
        template=custom_prompt_template,
        input_variables=["context", "question"]
    )

    return prompt

# Step 3: Load FAISS vector database
DB_FAISS_PATH = "vectorstore/db_faiss"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    DB_FAISS_PATH,
    embedding_model,
    allow_dangerous_deserialization=True
)

# Step 4: Create Retrieval QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=load_llm(),
    chain_type="stuff",
    retriever=db.as_retriever(
        search_kwargs={"k": 3}
    ),
    return_source_documents=True,
    chain_type_kwargs={
        "prompt": set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)
    }
)

# Step 5: Ask user query
user_query = input("\nWrite Query Here: ")

response = qa_chain.invoke({
    "query": user_query
})

# Step 6: Display results
print("\n========== MEDIBOT ANSWER ==========\n")
print(response["result"])

print("\n========== SOURCE DOCUMENTS ==========\n")

for i, doc in enumerate(response["source_documents"], start=1):
    print(f"Source {i}:")
    print("Page:", doc.metadata.get("page", "Unknown"))
    print("Content:", doc.page_content[:500])
    print("-" * 50)