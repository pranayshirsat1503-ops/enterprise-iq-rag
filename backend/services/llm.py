
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Locate the root EnterpriseIQ directory
ROOT_DIR = Path(__file__).resolve().parents[2]

# Explicitly load the project's .env
load_dotenv(ROOT_DIR / ".env", override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL")

print("Project directory:", ROOT_DIR)
print("Selected Groq model:", GROQ_MODEL)

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing")

if not GROQ_MODEL:
    raise ValueError("GROQ_MODEL is missing")



def get_llm():
    return ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0,
        max_tokens=4096,
        reasoning_effort="low"
    )
