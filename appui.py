import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
import os
import time
from langchain_community.document_loaders.csv_loader import CSVLoader

# Set up the Google API key (stored in Streamlit secrets, never in the repo)
os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]

# Define file path for the FAISS index
db_file_path = "FAISS_Index_v2"  # v2: built with gemini-embedding-001 (old index is incompatible)

# Initialize embeddings and language model
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

# Function to create a vector database from a data loader
def create_vector_db(loader):
    data = loader.load()
    # The free tier allows ~100 embedding requests per minute, so embed in
    # batches and wait between them instead of sending all rows at once.
    batch_size = 80
    db = None
    for i in range(0, len(data), batch_size):
        if i > 0:
            time.sleep(61)
        batch = data[i:i + batch_size]
        if db is None:
            db = FAISS.from_documents(batch, embeddings)
        else:
            db.add_documents(batch)
    db.save_local(db_file_path)

# Build the index once (only if missing) and reuse it across reruns
@st.cache_resource(show_spinner="Building the search index (first run takes a few minutes)...")
def get_faq_chain():
    if not os.path.exists(os.path.join(db_file_path, "index.faiss")):
        create_vector_db(load_csv("Ecomerese_data.csv"))
    return create_faq_chain()

# Function to create an FAQ retrieval chain
def create_faq_chain():
    db = FAISS.load_local(db_file_path, embeddings, allow_dangerous_deserialization=True)
    retriever = db.as_retriever(score_threshold=0.7)

    # Define prompt template
    prompt_template = PromptTemplate(
        template="""Given the following context and a question, generate an answer based on this context only.\n
        In the answer, provide as much text as possible from the 'response' section in the source document context without making many changes.\n
        If the answer is not found in the context, kindly state 'This question is not present in my database.' Do not make up an answer.\n
        CONTEXT: {context}\nQUESTION: {question}""",
        input_variables=["context", "question"]
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        input_key="Question",
        return_source_documents=False,
        chain_type_kwargs={"prompt": prompt_template}
    )
    return chain

# Function to load a CSV file
def load_csv(file_path):
    return CSVLoader(file_path=file_path)

# Load CSV data and create vector database
faq_chain = get_faq_chain()

# Streamlit UI setup
st.title("E-commerce FAQ Retrieval System🛒")
st.markdown(
    """
    <style>
        #MainMenu { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    This model is designed specifically for E-commerce purposes. It is trained using 200 Question-Answer pairs. 
    Asking questions beyond this scope might lead to inaccurate answers. 

    You can view all 200 questions [here](https://huggingface.co/datasets/MakTek/Customer_support_faqs_dataset) and ask similar or combined questions such as:

    - **"How can I create an account?"**
    - **"What payment methods do you accept?"**
    - **"How can I create an account and what payment methods do you accept?"**
    """,
    unsafe_allow_html=True
)

query = st.text_input("Enter your question:")
if st.button("🔮 Get Answer"):
    with st.spinner("🔄 Processing..."):
        result = faq_chain(query)
        if "result" in result:
            st.write(result["result"])
        else:
            st.write("Answer not found.")
