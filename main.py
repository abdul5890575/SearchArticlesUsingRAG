import streamlit as st
import os
import pickle
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from dotenv import load_dotenv
load_dotenv()

# llm = ChatOpenAI(model="gpt-5-nano")

st.title("Search new articles using URL")
st.sidebar.title("News article url")

urls=[]
file_path = 'faiss_vector_storage.pkl'
main_placefolder = st.empty()

for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

Processed_URL = st.sidebar.button("Process URL")
if Processed_URL:
    main_placefolder.text("Loading data....")
    loader = UnstructuredURLLoader(urls=urls)
    data = loader.load()
    main_placefolder.text("Splitting Data....")
    text_splitter = RecursiveCharacterTextSplitter(separators=['\n\n','\n','.',','],chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(data)
    #create embedding
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(docs, embeddings)

    #Save in file as substitute for DB
    with open(file_path, "wb") as f:
        pickle.dump(vectorstore, f)
    main_placefolder.text("Saved data....")

query = main_placefolder.text_input("Question: ")
if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstore = pickle.load(f)

        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )

        result = retriever.invoke(query)
        print(result)
        st.write(result)