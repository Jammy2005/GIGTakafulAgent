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

# memory = MemorySaver()
checkpointer = InMemorySaver()

load_dotenv()

CHROMA_PATH = "chroma"

llm = ChatOpenAI(model="gpt-4o", temperature=0)
guardrail_llm = llm.with_structured_output(GuardrailSchema) 
language_llm = llm.with_structured_output(LanguageSchema) 

    
    
def guardrail(state: State) -> Command[Literal["language_detection", "__end__"]]:
    
    # for m in state["messages"]:
    #     print(m)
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
            # "messages": [{"role": "user",
            #                 "content": f"Answer the question based on the above context: {msg}"
            #             }],
        }
    elif classification == "Arabic":
        print("ARABI")
        goto = "arabic_react_rag_agent"
        update = {
            "language_decision": classification,
            # "messages": [{"role": "user",
            #                 "content": f"جاوب على السؤال على أساس الكلام اللي فوق: {msg}"
            #             }],
        }
    else:
        raise ValueError(f"Invalid classification: {classification}")
    
    return Command(goto=goto, update=update)
    
    

# def arabic_RAG(state:State):
#     msg = state["messages"][-1].content
    
#     embedding_function = OpenAIEmbeddings()
#     db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)
    
#     # Search the DB.
#     results = db.similarity_search_with_relevance_scores(msg, k=3)

#     if len(results) == 0 or results[0][1] < 0.5:
#         print(f"Unable to find matching results.")
#         return
    
#     context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    
#     sources = []
#     for doc, _score in results:
#         sources.append(doc.metadata.get("source", None))
        
    
#     llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
#     ai_msg =llm.invoke(
#                 [{"role": "system", "content": arabic_rag_prompt.format(
#                     context = context_text,
#                     sources = sources
#                 )}] + state["messages"]
#             )

#     return {"messages": [ai_msg]}
    
# def make_retreival_query(state:State) -> Command[Literal["english_RAG"]]:
    
#     msg =llm.invoke(
#                 [{"role": "system", "content": retrieval_promt.format(
#                 )}] + state["messages"]
#             )
    
#     print (type(msg))
#     print ((msg.content))
#     rag_promt = msg.content
    
#     # state["messages"] = state["messages"] + {"role": "system", "content": rag_promt}
    
#     goto = "english_RAG"
#     update = {
#         "rag_prompt": rag_promt,
#     }
#     return Command(goto=goto, update=update)
    
    
# def english_RAG(state:State):
#     msg = state["messages"][-1].content
#     rag_msg = state["rag_prompt"]
#     print(rag_msg)
    
#     embedding_function = OpenAIEmbeddings()
#     db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)
    
#     print("HERE IS THE THING WE ARE SIMILIARITY SEARCHING ON:", rag_msg)
#     # Search the DB.
#     results = db.similarity_search_with_relevance_scores(msg, k=3)

#     # state["messages"][-1].content = state["messages"][-2].content
#     # state["messages"][-1].content = # delete this message
    
#     if len(results) == 0 or results[0][1] < 0.5:
#         print(f"Unable to find matching results.")
#         return
    
#     context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    
#     print(context_text)
    
#     sources = []
#     for doc, _score in results:
#         sources.append(doc.metadata.get("source", None))
        
    
#     llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
#     ai_msg =llm.invoke(
#                 [{"role": "system", "content": english_rag_prompt.format(
#                     context = context_text,
#                     sources = sources
#                 )}] + state["messages"]
#             )

#     return {"messages": [ai_msg]}

# def route_after_guardrail():
#     pass

# def language_decision():
#     pass


tool = [retrieve_relevent_context]
        
react_rag_agent = create_react_agent(llm, tool, prompt=SYSTEM_PROMPT, checkpointer=checkpointer)

arabic_react_rag_agent = create_react_agent(llm, tool, prompt=ARABIC_SYSTEM_PROMPT, checkpointer=checkpointer)

workflow = StateGraph(State)
    
# adding the nodes
workflow.add_node("guardrail", guardrail)
# workflow.add_node("make_retreival_query", make_retreival_query)
workflow.add_node("language_detection", language_detection)
# workflow.add_node("arabic_RAG", arabic_RAG)
# workflow.add_node("english_RAG", english_RAG)
workflow.add_node("react_rag_agent", react_rag_agent)
workflow.add_node("arabic_react_rag_agent", arabic_react_rag_agent)
# adding edges- most intermediary edges added via "Command" prompt

workflow.add_edge(START, "guardrail")

# workflow.add_edge("arabic_RAG", END)

# workflow.add_edge("english_RAG", END)

workflow.add_edge("react_rag_agent", END)
workflow.add_edge("arabic_react_rag_agent", END)

graph = workflow.compile()

# graph = workflow.compile(checkpointer=checkpointer)

# ans = graph.invoke({"messages":"can u help me with insurance stuff?"})

# print(ans["messages"][-1])


response = graph.invoke({"messages":"Mention all Insurance services by the company."}, config={"configurable": {"thread_id": "Thread123"}})

response = graph.invoke({"messages":"can u tell me more about fire insurance?"}, config={"configurable": {"thread_id": "Thread123"}})
    
for m in response["messages"]:
    m.pretty_print()
    
    
    