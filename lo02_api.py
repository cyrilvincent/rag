import uvicorn
from fastapi import FastAPI, Body
# pip install fastapi
# pip install uvicorn
import warnings
warnings.filterwarnings("ignore")
import os
os.environ["UNSTRUCTURED_DISABLE_NOTICE"] = "1"
import logging
logging.getLogger("unstructured").setLevel(logging.ERROR)
import langchain
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
# from langchain.chains import RetrievalQA
# New LCEL
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from langchain_community.document_loaders import DirectoryLoader
from langchain_openai import ChatOpenAI
import dotenv
langchain.__version__

dotenv.load_dotenv()
langchain.verbose = False
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vector_store = InMemoryVectorStore(embeddings)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

app = FastAPI()


@app.get("/")
def root():
    return {"message": "Hello World"}

@app.get("/index")
def index():
    loader = DirectoryLoader("data/books/")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    all_splits = text_splitter.split_documents(docs)
    vector_store.add_documents(documents=all_splits)
    return "indexed"


@app.get("/prompt/{p}")
def prompt(p: str):
    prompt = ChatPromptTemplate.from_template(
        "Réponds à la question en te basant uniquement sur le contexte suivant :\n{context}\n\nQuestion : {question}"
    )
    rag_chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )
    response = rag_chain.invoke(p)
    return response



if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)

