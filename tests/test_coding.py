from orchestrator.controller import handle_user_message_with_timer

# Test Prompt: Force the AI to calculate something complex
test_prompt = "give me a code to add two numbers in java "

print("🚀 Sending coding prompt to Agent...")
result = handle_user_message_with_timer(test_prompt)

print(f"🤖 Agent Response:\n{result}")