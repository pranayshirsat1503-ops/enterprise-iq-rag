
from sqlalchemy import inspect

from backend.database import Base, engine
from backend.models import ChatSession, ChatMessage

try:
    # Create tables defined in backend/models.py
    Base.metadata.create_all(bind=engine)

    # Verify that the tables exist
    inspector = inspect(engine)
    tables = inspector.get_table_names()

    print("Database tables created successfully!")

    for table in tables:
        print(f"- {table}")

except Exception as e:
    print("Table creation failed:", e)
