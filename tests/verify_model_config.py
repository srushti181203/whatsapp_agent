import os
import sys

def verify_gpt_model_usage():
    """
    Verifies if 'gpt-4o-mini' is configured in the LLM module.
    """
    print("\n" + "="*60)
    print("🔍 VERIFYING MODEL CONFIGURATION: gpt-4o-mini")
    print("="*60)
    
    # Construct path to llm/azure_openai.py
    base_dir = os.path.dirname(os.path.dirname(__file__))
    target_file = os.path.join(base_dir, "llm", "azure_openai.py")
    
    print(f"📂 Checking file: {target_file}")
    
    if not os.path.exists(target_file):
        print(f"❌ File not found: {target_file}")
        print("   Cannot verify model usage statically. Please ensure the file exists.")
        return

    try:
        with open(target_file, "r", encoding="utf-8") as f:
            content = f.read()
            
        # Check for the specific model name
        if "gpt-4o-mini" in content:
            print("\n✅ SUCCESS: Found 'gpt-4o-mini' in configuration!")
            
            # Print the context lines
            print("\n   Context found in file:")
            lines = content.splitlines()
            for i, line in enumerate(lines):
                if "gpt-4o-mini" in line:
                    print(f"   Line {i+1}: {line.strip()}")
                    
        else:
            print("\n⚠️  WARNING: 'gpt-4o-mini' NOT found in llm/azure_openai.py")
            print("   The agent might be using a different model or loading it from an environment variable.")
            print("   Please check your .env file or the 'get_gpt5_reasoning' function definition.")
            
    except Exception as e:
        print(f"❌ Error reading file: {e}")

if __name__ == "__main__":
    verify_gpt_model_usage()