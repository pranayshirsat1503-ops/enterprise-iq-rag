
from backend.database import engine, Base
from backend.models import ChatSession, ChatMessage, ChatJob

Base.metadata.create_all(bind=engine)

print("EnterpriseIQ database tables created successfully!")
