from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph import MessagesState
from utils import GuardrailSchema, LanguageSchema, english_rag_prompt, State, arabic_rag_prompt, retrieval_promt, SYSTEM_PROMPT, ARABIC_SYSTEM_PROMPT
from langgraph.types import interrupt, Command
from typing import Literal
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langgraph.checkpoint.memory import InMemorySaver
from tools import retrieve_relevent_context
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

checkpointer = InMemorySaver()

load_dotenv()

CHROMA_PATH = "chroma"

llm = ChatOpenAI(model="gpt-4o", temperature=0)
guardrail_llm = llm.with_structured_output(GuardrailSchema) 
language_llm = llm.with_structured_output(LanguageSchema) 

    
    
def guardrail(state: State) -> Command[Literal["language_detection", "__end__"]]:
    
    print (state["messages"])
    
    msg = state["messages"][-1].content
    
    result = guardrail_llm.invoke(
        state["messages"] + 
        [
            {"role": "system", "content": "Please deem this query as relevent or irrelevent. In the context of the eariler discussion."},
            {"role": "user", "content": msg},
        ]
    )
    
    classification = result.classification
    
    if classification == "appropriate":
        goto = "language_detection"
        update = {
            "guardrail_decision": result.classification,
        }
    elif classification == "inappropriate":
        goto = END
        update = {
            "guardrail_decision": classification,
        }
    else:
        raise ValueError(f"Invalid classification: {classification}")
    
    return Command(goto=goto, update=update)
    
    

def language_detection(state:State)-> Command[Literal["react_rag_agent", "arabic_react_rag_agent"]]:
    
    msg = state["messages"][-1].content
    
    result = language_llm.invoke(
        [
            {"role": "system", "content": "Please decide the language of this prompt"},
            {"role": "user", "content": msg},
        ]
    )
    
    classification = result.classification
    
    if classification == "English":
        print("ANGRAZI")
        goto = "react_rag_agent"
        update = {
            "language_decision": result.classification,
        }
    elif classification == "Arabic":
        print("ARABI")
        goto = "arabic_react_rag_agent"
        update = {
            "language_decision": classification,
        }
    else:
        raise ValueError(f"Invalid classification: {classification}")
    
    return Command(goto=goto, update=update)

tool = [retrieve_relevent_context]
        
react_rag_agent = create_react_agent(llm, tool, prompt=SYSTEM_PROMPT, checkpointer=checkpointer)

arabic_react_rag_agent = create_react_agent(llm, tool, prompt=ARABIC_SYSTEM_PROMPT, checkpointer=checkpointer)

workflow = StateGraph(State)
    
# adding the nodes
workflow.add_node("guardrail", guardrail)
workflow.add_node("language_detection", language_detection)
workflow.add_node("react_rag_agent", react_rag_agent)
workflow.add_node("arabic_react_rag_agent", arabic_react_rag_agent)

# most edges added via command
workflow.add_edge(START, "guardrail")
workflow.add_edge("react_rag_agent", END)
workflow.add_edge("arabic_react_rag_agent", END)

graph = workflow.compile()

# response = graph.invoke({"messages":"Mention all Insurance services by the company."}, config={"configurable": {"thread_id": "Thread123"}})

# response = graph.invoke({"messages":"can u tell me more about fire insurance?"}, config={"configurable": {"thread_id": "Thread123"}})
    
# for m in response["messages"]:
#     m.pretty_print()
    
    
    