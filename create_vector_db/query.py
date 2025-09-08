from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.prompts import ChatPromptTemplate
import openai 
from dotenv import load_dotenv
import os
import shutil
from langchain_openai import ChatOpenAI  # Add this import

load_dotenv()

def init_chat_model(model_name, temperature=0.0):
    return ChatOpenAI(model=model_name, temperature=temperature)

CHROMA_PATH = "chroma"
DATA_PATH = "output_data"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""


def main():
    
    query_text = "What is the purpose of this webiste?"
    
    # Prepare the DB.
    embedding_function = OpenAIEmbeddings ( )
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)
    
    # Search the DB.
    results = db.similarity_search_with_relevance_scores(query_text, k=3)

    if len(results) == 0 or results[0][1] < 0.5:
        print(f"Unable to find matching results.")
        return
    
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    print(context_text)
    
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    print(prompt)
    
    llm = init_chat_model("gpt-4o", temperature=0.0)
    response_text = llm.invoke(prompt)
    
    sources = []
    for doc, _score in results:
        sources.append(doc.metadata.get("source", None))
        
    formatted_response = f"Response: {response_text.content}\nSources: {sources}"
    print(formatted_response)
    
if __name__ == "__main__":
    
    main()