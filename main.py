import streamlit as st
import os
import pickle
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

from dotenv import load_dotenv
load_dotenv()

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
        
        llm = ChatOpenAI(model="gpt-5-nano", temperature=0)

        prompt = ChatPromptTemplate.from_template("""
        You are a helpful assistant.

        Answer the question using ONLY the context below.
        If the answer is not in the context, say you don't know.

        Context:
        {context}

        Question:
        {input}
        """)
    
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        # # Build RAG chain (LCEL style)
        rag_chain =  RunnableParallel({
            "answer": (
                        {
                            "context": retriever | format_docs,
                            "input": RunnablePassthrough(),
                        }
                        | prompt
                        | llm
                        | StrOutputParser()
                    ),
            "docs": retriever
            })

        answer = rag_chain.invoke(query)
        st.header("Answer")
        st.write(answer["answer"])

        st.subheader("Sources")
        for doc in answer["docs"]:
            st.write(doc.metadata.get("source"))