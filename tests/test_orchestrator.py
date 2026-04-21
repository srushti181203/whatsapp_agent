import pytest
import respx
import os
from httpx import Response
from dotenv import load_dotenv
from llm.azure_openai import get_gpt5_reasoning

load_dotenv()

@respx.mock
def test_whatsapp_orchestrator_logic():
    """
    This test 'tricks' the Azure OpenAI SDK into thinking it talked to GPT-4o-Mini.
    Uses endpoint from .env file dynamically.
    """
    # Get endpoint from env
    endpoint = os.getenv('AZURE_OPENAI_ENDPOINT', '').rstrip('/')
    deployment = os.getenv('AZURE_OPENAI_DEPLOYMENT', 'gpt-4o-mini')
    api_version = os.getenv('OPENAI_API_VERSION', '2024-06-01-preview')
    
    # Build the expected URL that Azure OpenAI client will call
    mock_url = f"{endpoint}/openai/deployments/{deployment}/chat/completions"
    
    # 1. SETUP THE INTERCEPTOR - intercept calls to Azure
    mock_route = respx.post(mock_url, params={"api-version": api_version}).mock(
        return_value=Response(
            200, 
            json={
                "id": "chatcmpl-mock_123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": deployment,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "I will search the PDF for your invoice."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 12, "total_tokens": 21}
            }
        )
    )

    # 2. TRIGGER YOUR CODE
    user_query = "Find my invoice for last month."
    
    result = get_gpt5_reasoning(user_query)

    # 3. VALIDATION (The Assertion)
    # This checks if the word 'invoice' exists in the mocked response
    assert "invoice" in result.lower()
    
    # This ensures our Mock Interceptor was actually used
    assert mock_route.called
    
    print(f"\n✅ Mock Success! Response received: {result}")