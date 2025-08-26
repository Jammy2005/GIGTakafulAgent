from fastapi import FastAPI, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import base64
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel
from agent import graph
from fastapi.staticfiles import StaticFiles

THREAD_ID = "123"

class QueryRequest(BaseModel):
    message: str 

app = FastAPI(title="GIG Virtual Agent API")

app.mount("/static", StaticFiles(directory="/Users/ahmadjamshaid/Desktop/DPS-Agentic/website_chatbot/UI/static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # tighten to your actual origin(s)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
async def serve_home():
    try:
        with open("UI/dpsk_bot.html", "r", encoding='utf-8') as file:
            html_content = file.read()
        return HTMLResponse(content=html_content)
    except FileNotFoundError:
        return HTMLResponse(content="<h1>Page not found</h1>", status_code=404)

@app.post("/chat-response")
async def chat_response(req: QueryRequest):
    print(req.message)
    response = graph.invoke({"messages":[("user", req.message)]}, config={"configurable": {"thread_id": THREAD_ID}})
    
    rezzy = response["messages"][-1].content
    print (rezzy)
    print(type(rezzy))
    
    return {"response": rezzy}
    