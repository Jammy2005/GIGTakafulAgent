from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph import MessagesState
from utils import GuardrailSchema
from langgraph.types import interrupt, Command
from dotenv import load_dotenv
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
from langchain_core.messages import HumanMessage

load_dotenv()

llm = ChatOpenAI(model="gpt-4o", temperature=0)

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

class State(MessagesState):
    pass

CHROMA_PATH = "chroma"

def rag_retreival_node(state:State):
    
    query_text = state["messages"][-1].content
    print (query_text)
    # Prepare the DB.
    embedding_function = OpenAIEmbeddings()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)
    
    # Search the DB.
    results = db.similarity_search_with_relevance_scores(query_text, k=3)

    if len(results) == 0 or results[0][1] < 0.5:
        print(f"Unable to find matching results.")
        return
    
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    # print(context_text)
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    
    response_text = llm.invoke(prompt)
    
    sources = []
    for doc, _score in results:
        sources.append(doc.metadata.get("source", None))
        
    formatted_response = f"Response: {response_text.content}\nSources: {sources}"
    print(formatted_response)
    
    
def main():
    
    workflow = StateGraph(State)
    workflow.add_node("rag_retreival_node", rag_retreival_node)

    workflow.add_edge(START, "rag_retreival_node")
    workflow.add_edge("rag_retreival_node", END)
    
    graph = workflow.compile()
    
    graph.invoke({"messages": [HumanMessage(content="What is this website about?")]})
    

    
    graph = workflow.compile()
    
    graph.invoke({"messages":"What is this website about?"})

if __name__ == "__main__":
    graph = main()