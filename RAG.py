#ingest PDF File
# extract text from PDF and split into small chunks
# send the chunks to the embedding model
# save the embeddings to a vector database
# perform similarity search on the vector database to find relevant chunks
# retrieve the similar documents and present them to the user

# run pip install -r requirements.txt to install the required packages

import streamlit as st
import os
import logging 
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.document_loaders import OnlinePDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter 
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain.retrievers.multi_query import MultiQueryRetriever
import ollama


# configure logging 

logging.basicConfig(level=logging.INFO)

# constants


MODEL = "llama3"
EMBEDDING_MODEL = "nomic-embed-text"
VECTOR_STORE_NAME = "simple-rag"
PERSIST_DIRECTORY = "./chroma_db"




def ingest_pdf(doc_path):
    """load pdf document"""
    # local pdf file upload
    if os.path.exists(doc_path):
        loader = UnstructuredPDFLoader(file_path=doc_path)
        data = loader.load()
        logging.info("PDF document loaded successfully")
        return data
    else:
        logging.error("No file path provided")
        st.error("Please upload a file first")
        return None

    
# split_document function to split the document into smaller chunks

def split_document(documents):
    """split document into smaller chunks"""
    # Split the text into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=300
    )
    chunks = text_splitter.split_documents(documents)
    
    logging.info("Document split into chunks")
    return chunks

@st.cache_resource
def load_vector_db(doc_path):
    """load and create vector database from chunks"""
    if not doc_path:
        st.warning(" Please upload a PDF first.")
        return None

    ollama.pull(EMBEDDING_MODEL)
    embedding = OllamaEmbeddings(model=EMBEDDING_MODEL)

    if os.path.exists(PERSIST_DIRECTORY):
        vector_db = Chroma(
            embedding_function=embedding,
            collection_name=VECTOR_STORE_NAME,
            persist_directory=PERSIST_DIRECTORY
        )
        logging.info("Vector database loaded from existing directory")
    else:
        data = ingest_pdf(doc_path)
        if not data:
            return None
        chunks = split_document(data)
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embedding,
            collection_name=VECTOR_STORE_NAME,
            persist_directory=PERSIST_DIRECTORY
        )
        vector_db.persist()
        logging.info("Vector database created and persisted")
    return vector_db


def create_retrieve(vector_db, llm):
    """create a multi-query retriever"""
    QUERRY_PROMPT = PromptTemplate(
        input_variables=["question"],
        template="""You are an AI assistant. Generate five rephrased versions of the following user question to improve retrieval of relevant documents from a vector database.

        Your goal is to generate different perspectives or wordings of the question to enhance search diversity.

        Separate each alternative with a newline.

        Original question: {question}"""
    )

    retriever = MultiQueryRetriever.from_llm(
        vector_db.as_retriever(),
        llm,
        prompt=QUERRY_PROMPT,
    )
    logging.info("Retriever created successfully")
    return retriever

def create_chain(retriever, llm):
    """create a chain to process the query and retrieve relevant documents"""
    
    # rag prompt
    template = """ Answer the questions based ONLY on the following context:
    {context}
    Question: {question}
    """

    prompt = ChatPromptTemplate.from_template(template)


    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    logging.info("Chain created successfully")
    return chain

           

def main():
    st.title(" Document Assistant")

     # ---  Upload Section ---
    uploaded_file = st.file_uploader("Upload a PDF document", type="pdf")
    if not uploaded_file:
        st.info(" Please upload a PDF document to begin.")
        return

    os.makedirs("data", exist_ok=True)  # ensure directory exists
    DOC_PATH = os.path.join("data", uploaded_file.name)

    # save uploaded file to disk
    with open(DOC_PATH, "wb") as f:
        f.write(uploaded_file.read())
    st.success(" PDF uploaded successfully.")

    # ---  Question Input ---
    user_input = st.text_input("Enter your question:")

    if user_input:
        with st.spinner(" Connecting to Ollama..."):
            try:
                llm = ChatOllama(model=MODEL)
                st.success(" Connected to Ollama")
            except Exception as e:
                st.error(f" Failed to connect to Ollama: {e}")
                return

        with st.spinner(" Loading or creating vector database..."):
            try:
                vector_db = load_vector_db(DOC_PATH)
                if not vector_db:
                    st.error(" Vector DB not loaded.")
                    return
                st.success(" Vector DB ready")
            except Exception as e:
                st.error(f" Failed to load vector DB: {e}")
                return

        with st.spinner(" Setting up retriever and chain..."):
            try:
                retriever = create_retrieve(vector_db, llm)
                chain = create_chain(retriever, llm)
                st.success(" Ready to answer your question")
            except Exception as e:
                st.error(f" Failed setting up RAG chain: {e}")
                return

        with st.spinner(" Generating answer..."):
            try:
                res = chain.invoke({"question": user_input})
                st.markdown("###  Assistant's Answer:")
                st.write(res)
            except Exception as e:
                st.error(f" Error generating answer: {e}")
    else:
        st.info(" Please enter a question to get started.")
    
if __name__ == "__main__":
    main()


    