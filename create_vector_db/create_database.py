from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import os, shutil
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = "chroma"
DATA_PATH = "output_data"

def load_documents():
    loader = DirectoryLoader(DATA_PATH, glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()
    return documents

def split_text(documents: list[Document]):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, 
        chunk_overlap=500, 
        length_function=len, 
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(documents)

    print (f"Split {len (documents)} documents into {len (chunks) }• chunks.")

    document = chunks [10]
    print (document.page_content)
    print (document.metadata)
    
    return chunks

def save_to_chroma(chunks: list[Document]):

    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    db = Chroma.from_documents(
        chunks,
        OpenAIEmbeddings(),
        persist_directory=CHROMA_PATH
    )
    
    # db.persist()
    print(f" Saved {len(chunks) } chunks to {CHROMA_PATH}.")

def main():
    documents = load_documents()
    chunks = split_text(documents)
    save_to_chroma(chunks)
    
if __name__ == "__main__":
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI()
    llm.invoke("Hello, world!")
    
    main()
    
    