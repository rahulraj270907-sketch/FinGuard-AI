
from api.database import Base, engine
from api import models

Base.metadata.create_all(bind=engine)

print("FinGuard AI database tables created successfully!")
