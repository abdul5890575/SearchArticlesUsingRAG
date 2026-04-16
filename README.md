# 📚 News Article Q&A System (RAG with LangChain + FAISS + Streamlit)

## 🖼️ Project Screenshot

![Project Screenshot](./im.png)

> Replace the image above with your actual screenshot inside the `assets/` folder.

---

## 🚀 Overview

This project is an AI-powered **Retrieval-Augmented Generation (RAG)** system that allows users to:

- Ingest news articles from URLs  
- Convert text into embeddings  
- Store and search using FAISS vector database  
- Ask natural language questions  
- Receive AI-generated answers with sources  

Built using **Streamlit, LangChain, OpenAI, and HuggingFace embeddings**.

---

## 🧠 Architecture

User Query → Retriever → Vector DB → Context → LLM → Answer + Sources

---

## ⚙️ Tech Stack

- Python  
- Streamlit  
- LangChain (LCEL)  
- OpenAI API  
- HuggingFace Embeddings  
- FAISS Vector Store  

---

## 🧠 Core Concepts Implemented

### 1. Retrieval-Augmented Generation (RAG)
The system retrieves relevant documents before sending context to the LLM to reduce hallucination.

---

### 2. Embeddings
Text is converted into vectors using:

sentence-transformers/all-MiniLM-L6-v2

---

### 3. Vector Database (FAISS)
Stores embeddings and performs semantic similarity search.

---

### 4. LangChain LCEL (Chains)

Pipeline structure:

retriever | format_docs | prompt | llm | output_parser

Each step is a modular “Runnable”.

---

### 5. Map-Reduce Concept

- Map: Split documents into chunks  
- Reduce: Combine chunks into vector store for retrieval  

---

### 6. Retrievers

Converts queries into semantic search:

vectorstore.as_retriever(search_type="similarity", k=3)

---

### 7. Prompt Engineering

Ensures grounded answers:

Use ONLY the context provided. If not found, say I don't know.

---

### 8. Source Attribution

Each response includes document metadata:

doc.metadata["source"]

---

## 📁 Project Structure

project-root/
 ├── main.py
 ├── faiss_vector_storage.pkl
 ├── .env
 ├── requirements.txt
 └── assets/
      └── screenshot.png

---

## 🔐 Environment Variables

Create a .env file:

OPENAI_API_KEY=your_api_key_here

---

## ▶️ How to Run

pip install -r requirements.txt
streamlit run main.py

---

## 💡 Example Output

Question: What did Trump say about Iran?

Answer: Trump stated that Iran has agreed to not pursue nuclear weapons...

Sources:
- https://example-news-site.com/article

---

## 📌 Key Skills Demonstrated

- LLM Application Development  
- RAG Architecture Design  
- Vector Databases (FAISS)  
- LangChain Pipelines (LCEL)  
- Prompt Engineering  
- Data Ingestion & Processing  
- API Integration (OpenAI)  

---

## 🚀 Future Improvements

- Add reranking (Cohere / Cross-Encoder)  
- Switch FAISS → Pinecone / Weaviate  
- Add streaming responses  
- Add chat memory  
- Add citation highlighting  

---

## 🖼️ Screenshot Slot

Place your image here:

/assets/screenshot.png
