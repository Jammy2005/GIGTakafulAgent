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
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
load_dotenv()

llm = ChatOpenAI(model="gpt-4o", temperature=0)

CHROMA_PATH = "chroma"

@tool
def retrieve_relevent_context(query_text:str):
    """
    Retrieve grounded website context for the user's question.

    How to write query_text
    - Be concise and keyword-rich; avoid full sentences.
    - Include likely product/category terms + synonyms in EN/AR when useful.
      Examples:
        - "fire insurance coverage exclusions | حريق | المنزل | property"
        - "home insurance Kuwait claims process | المطالبات | المستندات المطلوبة"
        - "pet takaful benefits limits deductibles | الحيوانات الأليفة"
    - If the first result set is weak, CHANGE the query: broaden (fewer terms),
      then narrow (add product names, synonyms, or Arabic/English variants).
    - DO NOT USE THE COMPANY NAME 'GIG Takaful'

    Behavior (what this tool should do)
    1) Run a similarity search over the vector DB with the provided query_text.
    2) Return up to 3-5 of the most relevant chunks, **including**:
       - snippet text
       - source metadata (e.g., page title/slug and URL if available)
       - a simple relevance score (0-1) if your DB returns one
    3) If no chunk meets a reasonable relevance threshold (e.g., ~0.5), return
       an explicit signal like: { "no_strong_hits": true } so the agent can retry.
    4) Do NOT fabricate or summarize beyond the retrieved text; the agent will do that.

    Retry guidance for the agent
    - If the tool response indicates weak/no hits, the agent MUST try again with
      a different query_text (e.g., change language, add/remove a synonym, switch from
      'fire insurance' to 'home/property coverage' or vice versa).
    - After ~5 total attempts in one user turn, the agent should stop and report
      that the indexed content doesn't contain the answer.
      
    """
    
    embedding_function = OpenAIEmbeddings()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)
    
    # Search the DB.
    results = db.similarity_search_with_relevance_scores(query_text, k=3)

    if len(results) == 0 or results[0][1] < 0.5:
        print(f"Unable to find matching results.")
        return
    
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    
    sources = []
    for doc, _score in results:
        sources.append(doc.metadata.get("source", None))
    
    return context_text, sources
        
tool = [retrieve_relevent_context]
        
react_rag_agent = create_react_agent(llm, tool, checkpointer=memory)

# response = agent_executor.invoke({"messages":"Mention all Insurance services by the company."}, config={"configurable": {"thread_id": "Thread123"}})

# response = agent_executor.invoke({"messages":"can u tell me more about fire insurance?"}, config={"configurable": {"thread_id": "Thread123"}})


# for m in response["messages"]:
#     m.pretty_print()
    