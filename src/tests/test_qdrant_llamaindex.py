from src.core.clients import init_clients
from src.core.config import settings

# Initialize your backend just like in app.py
qdrant_client, _, _, _, _ = init_clients()

# Fetch a large batch of chunks directly from Qdrant
scroll_results = qdrant_client.scroll(
    collection_name=settings.collection_name,
    limit=1000,
    with_payload=True
)

# Search the raw text of every chunk in the database for the fee amount
found = False
for record in scroll_results[0]:
    text = record.payload.get("text", "")
    if "$66,000,000" in text or "$100,000,000" or "Section 8.3(a)" in text:
        print("✅ FOUND THE TEXT IN QDRANT!")
        found = True
        break

if not found:
    print("❌ TEXT IS MISSING. INGESTION FAILED.")