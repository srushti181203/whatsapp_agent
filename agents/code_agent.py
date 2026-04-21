import os
import re
# IMPORT: Using Azure OpenAI for code generation
from llm.azure_openai import get_gpt5_reasoning 

def generate_code(user_query, context=""):
    """
    Takes the user's request and any PDF context, then 
    asks the LLM to generate code in the language requested by the user.
    """
    
    # Constructing the instructions for the AI
    prompt = f"""
    SYSTEM INSTRUCTIONS:
    You are an expert programmer. Generate clean, runnable code.
    Use the language requested by the user.
    Return ONLY the code. Do not include markdown backticks (```) or explanations.

    USER CONTEXT FROM PDF:
    {context if context else "No additional context provided."}

    USER REQUEST:
    {user_query}
    
    CODE:
    """

    try:
        # Call the Azure OpenAI reasoning function
        code = get_gpt5_reasoning(prompt)
        
        # Remove markdown fences for any language tag if the model adds them.
        code = re.sub(r"^```[^\n]*\n", "", code.strip())
        code = re.sub(r"\n```$", "", code.strip())
        code = code.replace("```", "").strip()
        
        return code

    except Exception as e:
        print(f"❌ Error in Code Generation: {e}")
        # Fallback code so the sandbox doesn't crash during testing
        return "print('Error: Could not generate code from LLM.')"
