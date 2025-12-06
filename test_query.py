import requests
import json

# URL of your running Flask app
URL = "http://127.0.0.1:5000/query"

# Your query
data = {
    "query": "How can I reset my password?",
    "top_k": 4  # optional, default is 4
}

try:
    response = requests.post(URL, json=data)
    response.raise_for_status()  # Raise error if status != 200
    result = response.json()
    print("Query:", result.get("query"))
    print("Answer:", result.get("answer"))
    print("\nRetrieved context chunks:")
    for chunk in result.get("retrieved", []):
        print(f"- Source: {chunk['meta']['source']} (chunk {chunk['meta']['chunk_id']})")
        print(f"  Text: {chunk['text'][:100]}...")  # show first 100 chars
except requests.exceptions.RequestException as e:
    print("Error:", e)
