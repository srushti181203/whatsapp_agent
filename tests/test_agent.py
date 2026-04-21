import os
from openai import AzureOpenAI, OpenAI
from dotenv import load_dotenv

load_dotenv()

# --- CLIENT 1: AZURE ---
azure_client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    api_version="2024-02-01",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)

# --- CLIENT 2: OLLAMA CLOUD (Free Tier) ---
ollama_client = OpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL"), # Must be https://ollama.com/api
    api_key=os.getenv("OLLAMA_API_KEY")    # Your free cloud key
)

def test_hybrid_flow():
    user_input = "Generate code to add two numbers."
    print(f"🚀 Running Hybrid Flow...")
    
    try:
        # 1. Azure Steps (Fast)
        embed = azure_client.embeddings.create(
            input=[user_input], 
            model=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        )
        print("✅ Azure Embedding: Success")

        # 2. Ollama Cloud Step (Heavy Logic)
        print(f"⏳ Calling Ollama Cloud ({os.getenv('OLLAMA_MODEL')})...")
        oll_resp = ollama_client.chat.completions.create(
            model=os.getenv("OLLAMA_MODEL"),
            messages=[{"role": "user", "content": f"Analyze: {user_input}"}]
        )
        print(f"✅ Ollama Success: {oll_resp.choices[0].message.content[:100]}...")

    except Exception as e:
        # This will now catch if the key is wrong or URL is missing
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_hybrid_flow("give me code to add two numbers in java  give full code and give the output in the form ehich contoller.py contains ")
