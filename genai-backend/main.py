from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import os
import google.generativeai as genai
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# Load environment variables
load_dotenv()

# FastAPI setup
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database setup
DATABASE_URL = "mysql+mysqlconnector://root:poojitha@localhost:3306/chatbot_db"  # update credentials as needed
engine = create_engine(DATABASE_URL, echo=True)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

class ChatMessage(Base):
    __tablename__ = 'chat_messages'
    id = Column(Integer, primary_key=True, index=True)
    user_message = Column(String(500))
    bot_response = Column(String(1000))

Base.metadata.create_all(bind=engine)

# Pydantic models
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    new_message: str

class ChatResponse(BaseModel):
    message: str

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=500, detail="API key not configured")

        # Configure Gemini
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.0-flash')

        conversation_history = [
            {"role": msg.role, "parts": [{"text": msg.content}]}
            for msg in request.messages
        ]
        conversation_history.append({
            "role": "user",
            "parts": [{"text": request.new_message}]
        })

        # Get Gemini response
        response = model.generate_content(
            contents=conversation_history,
            generation_config=genai.types.GenerationConfig(max_output_tokens=150)
        )

        if not response.parts:
            raise HTTPException(status_code=500, detail="No response parts returned by Gemini API")

        bot_reply = response.parts[0].text.strip()

        # Save to MySQL
        db = SessionLocal()
        try:
            db_message = ChatMessage(user_message=request.new_message, bot_response=bot_reply)
            db.add(db_message)
            db.commit()
        finally:
            db.close()

        return ChatResponse(message=bot_reply)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

# Run server
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)
