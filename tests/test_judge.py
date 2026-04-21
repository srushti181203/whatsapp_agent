import time
import os
from dotenv import load_dotenv

# 1. Import your agent's brain
# Ensure your folder structure has orchestrator/controller.py
from orchestrator.controller import process_request 

load_dotenv()

def run_benchmark():
    # Define your "Ground Truth" (The perfect answers)
    test_cases = [
        {
            "question": "What is the total amount on the invoice?",
            "expected": "2,596.00"
        }
    ]

    for case in test_cases:
        print(f"Testing Question: {case['question']}")
        
        # 2. Get the actual answer from your AI Agent
        start_time = time.time()
        bot_answer = process_request(case["question"])
        latency = time.time() - start_time

        # 3. Create the prompt for the "Judge" (Ollama)
        # In a real scenario, you'd send this string to the Ollama API using
        # `get_ollama_response` or similar wrapper.
        judge_prompt = (
            f"Reference Answer: {case['expected']}\n"
            f"Agent Answer: {bot_answer}\n"
            f"Does the Agent answer match the Reference Answer? (YES/NO)"
        )

        print(f"⏱️ Latency: {latency:.2f}s")
        print(f"🤖 Agent Said: {bot_answer}")
        print(f"⚖️ Judge Prompt Prepared: \n{judge_prompt}")
        
        # Check if the expected number is at least inside the bot's answer
        if case['expected'] in bot_answer:
            print("✅ RESULT: PASS (Manual Match)")
        else:
            print("❌ RESULT: FAIL (Manual Match)")

if __name__ == "__main__":
    run_benchmark()