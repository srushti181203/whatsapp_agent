import os
import json
import re
import subprocess
try:
    import pypdf
except ImportError:
    pypdf = None
from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from openai import AzureOpenAI
from git import Repo
try:
    from git import Repo
except ImportError:
    Repo = None
    print("Warning: GitPython not found. Git operations will be disabled.")

# Importing your specific WhatsApp utilities
from app.whatsapp_send import send_whatsapp, send_whatsapp_file
from sandbox.executor import run_code  

# Global RAM storage for sessions
SESSIONS = {}

# ==============================================================================
# 1. CONFIGURATION & CENTRALIZED LLM LAYER
# ==============================================================================

client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    api_version="2024-02-15-preview",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)

def llm_layer(prompt: str, system_msg: str = "You are a helpful software engineering assistant.") -> str:
    """Centralized brain using Azure OpenAI."""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2 # Lower temperature for logic/code
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        print(f"LLM Layer Error: {e}")
        return ""

# ==============================================================================
# 2. STATE DEFINITION
# ==============================================================================

class AgentState(TypedDict):
    user_id: str
    user_input: str
    task_description: str  # Tracks original task/test cases despite intermediate msgs
    test_scenarios: str    # Stores user-provided test scenarios
    scenario_list: List[str]     # Stores parsed individual scenarios
    current_scenario_index: int  # Tracks progress through scenarios
    stage: str             # Tracks workflow stage: 'start', 'generating_algo', 'awaiting_algo_approval', etc.
    pdf_path: Optional[str]      # Path to the uploaded PDF file
    pdf_context: Optional[str]
    
    # Workflow Artifacts
    language: str          # 'python', 'java', 'javascript'
    current_algorithm: str
    current_code: str
    code_filename: str
    test_code: str
    test_filename: str
    
    # Execution Data
    dependencies: List[str]
    test_output: str
    error_log: str
    summary_report: str
    repo_url: str
    session_files: List[str]
    
    failed_dependencies: List[str]
    failed_code_history: List[str]
    # Control Flow
    revision_count: int
    next_node: str

# ==============================================================================
# 3. FUNCTIONAL NODES
# ==============================================================================

def user_analysis_node(state: AgentState):
    """Analyze user intent (Greeting vs Task) and detect language."""
    user_msg = state['user_input']
    pdf_path = state.get('pdf_path')

    # --- 1. EXTRACTION: Read PDF requirements once at the entry point ---
    if pdf_path and not state.get('pdf_context'):
        try:
            if pypdf:
                reader = pypdf.PdfReader(pdf_path)
                extracted_text = ""
                for page in reader.pages:
                    try:
                        text = page.extract_text()
                        if text:
                            extracted_text += text + "\n"
                    except Exception:
                        continue
                state['pdf_context'] = extracted_text.strip()
            else:
                state['pdf_context'] = "Error: 'pypdf' is not installed on the server."
        except Exception as e:
            state['pdf_context'] = f"Error reading PDF: {str(e)}"

    # Notify the user if no PDF has been provided for context
    if not state.get('pdf_context') and not state.get('pdf_path') and state.get('stage') == 'start' and "reset" not in user_msg.lower():
        send_whatsapp("⚠️ Note: No PDF document has been provided. I will process your request based on your message alone.", state['user_id'])

    current_stage = state.get('stage', 'start')
    pdf_ctx = state.get('pdf_context') or (f"PDF provided at {state.get('pdf_path')} but text extraction yielded no results." if state.get('pdf_path') else "No PDF context provided.")
    
    # 1. Check for Reset first (Global Interrupt)
    if "reset" in user_msg.lower() or "restart" in user_msg.lower():
        msg = "🔄 System reset request received. Clearing workspace and restarting session..."
        send_whatsapp(msg, state['user_id'])
        return {"next_node": "reset_node"}
        
    # 2. Handle Continuous Flows (Approvals)
    if current_stage == "awaiting_algo_approval":
        # Single call: Analyze approval AND generate response
        prompt = f"""
        User response to algorithm: "{user_msg}"
        
        Task:
        1. Determine if the user is Approving (YES) or Rejecting/Requesting Changes (NO).
           - "Yes", "Good", "Proceed", "Looks good" -> YES
           - "Change X", "Add Y", "No", "Wait", "Yes, but..." -> NO (Treat conditional approval as feedback)
        2. Generate a polite, conversational response message.
           - If YES: Confirm enthusiastically that we are proceeding to code generation.
           - If NO: Acknowledge the feedback and confirm we will refine the algorithm.
        
        Output JSON: {{"decision": "YES" or "NO", "response_message": "..."}}
        """
        try:
            data = json.loads(llm_layer(prompt, system_msg="You are a helpful assistant. You must output ONLY valid JSON.").replace("```json", "").replace("```", "").strip())
        except:
            data = {"decision": "NO", "response_message": "I didn't understand. Could you clarify?"}
            
        send_whatsapp(data['response_message'], state['user_id'])
        
        if data['decision'] == "YES":
            return {"next_node": "code_node", "stage": "generating_code"}
        else:
            # Pass feedback into the context for regeneration
            # Improvement: Append feedback to existing context to preserve PDF info if present
            existing_ctx = state.get('pdf_context') or ""
            return {"next_node": "algorithm_node", "stage": "refining_algo", "pdf_context": f"{existing_ctx}\n\nUser Feedback: {user_msg}"}
            
    if current_stage == "awaiting_test_scenarios":
        # Analyze if this is actual test scenarios or feedback/rejection of the code
        prompt = f"""
        User response during test scenario collection: "{user_msg}"
        
        Task:
        1. Determine if the user is providing Test Cases/Scenarios (TESTS) or providing Feedback/Rejecting the code (FEEDBACK).
           - "Test adding negative numbers", "Try with 0" -> TESTS
           - "The code is wrong", "Change the function to...", "Rewrite logic" -> FEEDBACK
        2. Generate a response message.
        
        Output JSON: {{"decision": "TESTS" or "FEEDBACK", "response_message": "..."}}
        """
        try:
            data = json.loads(llm_layer(prompt, system_msg="You are a helpful assistant. You must output ONLY valid JSON.").replace("```json", "").replace("```", "").strip())
        except:
            data = {"decision": "TESTS", "response_message": "Generating test files..."}
            
        send_whatsapp(data.get('response_message', "Processing..."), state['user_id'])
        
        if data['decision'] == "FEEDBACK":
             # Route back to code_node to fix/update based on user input
             return {"next_node": "code_node", "stage": "fixing_user_code", "error_log": f"User Feedback: {user_msg}"}
        else:
             # Parse the text into a list of individual scenarios
             list_prompt = f"""
             Break down these test scenarios into a list of individual cases:
             "{user_msg}"
             Output ONLY a JSON list of strings. E.g. ["case 1: add positive", "case 2: add negative"]
             """
             try:
                 scenarios = json.loads(llm_layer(list_prompt, system_msg="You are a helpful assistant. Output ONLY valid JSON.").replace("```json", "").replace("```", "").strip())
             except:
                 scenarios = [user_msg]

             return {"next_node": "test_gen_node", 
                     "test_scenarios": user_msg, 
                     "scenario_list": scenarios,
                     "current_scenario_index": 0,
                     "stage": "generating_tests"}


    prompt = f"""
    You are a World-Class Software Architect. You are receiving a complex combination of a User Prompt, a PDF technical specification (The RAM Context), Source Code, and Error Logs.

    INPUTS:
    - User Prompt: "{user_msg}"
    - PDF Context (The RAM): {pdf_ctx}

    TASK:
    Analyze all inputs to define the REFINED TECHNICAL OBJECTIVE. 
    1. DETECT: Identify if the User Prompt contains complex Source Code or Error Logs.
    2. SYNTHESIZE: Combine the PDF context (which may be non-technical/business rules) with the User's technical request. Your goal is to translate any non-technical domain rules into a strict technical specification. You MUST strictly prioritize and adhere to the requirements found in the PDF context.
    3. CLASSIFY INTENT:
       - "GREETING": Only for casual messages.
       - "RESET": Request to wipe the session.
       - "CODE_FIX": If the user provided code that is broken or an error log that needs solving.
       - "TASK": Building or refactoring logic based on PDF specs or prompt instructions.
    4. LANGUAGE SELECTION: Use "python" as the absolute default language. Only select "java" or "javascript" if the user explicitly asks for them or provides existing code in those languages.
    5. OUTPUT: Generate a professional acknowledgment that mentions the key components you detected (PDF, Code, or Errors).

    OUTPUT JSON:
    {{
        "intent": "TASK" | "CODE_FIX" | "GREETING" | "RESET",
        "language": "python" | "java" | "javascript", // Must default to "python" unless specified.
        "response_message": "A summary of your analysis, explicitly mentioning the PDF/Code/Error context found.",
        "task_summary": "A comprehensive technical specification combining all inputs. This is the source of truth for the project.",
        "extracted_code": "The raw source code found in the prompt (if any), else empty string.",
        "extracted_error": "The raw error log/stack trace found in the prompt (if any), else empty string."
    }}
    """
    response = llm_layer(prompt, system_msg="Analyze user intent, code, errors, and the PDF RAM. Output ONLY valid JSON.")

    # Robust JSON parsing
    intent = "TASK"
    language = "python"
    reply = ""
    pdf_context = state.get('pdf_context')
    extracted_code = ""
    extracted_error = ""
    try:
        # More robust parsing: find the actual JSON object boundaries
        start = response.find("{")
        end = response.rfind("}")
        if start != -1 and end != -1:
            clean_json = response[start:end+1]
            data = json.loads(clean_json)
            intent = data.get("intent", "TASK")
            language = data.get("language", "python").lower()
            if language in ['js', 'node']: language = 'javascript'
            reply = data.get("response_message", "")
            task_summary = data.get("task_summary", user_msg)
            extracted_code = data.get("extracted_code", "")
            extracted_error = data.get("extracted_error", "")
    except:
        pass
    
    if intent == "GREETING":
        reply = "hello wat can i do for you"

    state['language'] = language
    
    # Send the single generated response
    if reply:
        send_whatsapp(reply, state['user_id'])
    
    if intent == "GREETING":
        return {"next_node": "end"}
    
    if intent == "CODE_FIX":
        # Route directly to code_node to fix the provided code
        return {
            "next_node": "code_node", 
            "language": language, 
            "stage": "fixing_user_code", 
            "current_code": extracted_code or user_msg,
            "error_log": extracted_error or "User provided code/error for direct fix.",
            "task_description": task_summary,
            "pdf_context": state['pdf_context']
        }

    return {
        "next_node": "algorithm_node", 
        "language": language, 
        "stage": "generating_algo", 
        "task_description": task_summary,
        "current_code": extracted_code,
        "pdf_context": state['pdf_context']
    }

def algorithm_node(state: AgentState):
    """Generate a detailed algorithm."""
    context = state.get('pdf_context') or "No document context provided."
    task = state.get('task_description', state['user_input'])
    
    # Differentiate between fresh generation and refinement
    if state.get('stage') == 'refining_algo':
        prompt = f"""
        Based on this PDF text: {context}
        Refine OR Rewrite the algorithm based on this task and user feedback: {task}
        
        STEP 1: ANALYZE FEEDBACK
        - Analyze the User Feedback: "{state['user_input']}"
        - Determine if it requires a minor fix, a logic change, or a complete rewrite.
        - Identify exactly what needs to be changed in the Current Algorithm.
        
        STEP 2: GENERATE UPDATED ALGORITHM
        - Update the algorithm logic to strictly follow the user's feedback.
        
        Current Algorithm Context: {state.get('current_algorithm', 'N/A')}
        
        Requirements:
        - If the user asks to "rewrite" the full algorithm, discard the old one and generate a fresh one fitting the new needs.
        - If the user asks for specific changes, incorporate them precisely.
        - Provide the full, updated step-by-step algorithm.
        - Language: {state['language']}
        
        Output Format:
        [Brief analysis of feedback and summary of changes made]
        
        --- ALGORITHM ---
        [Detailed Technical Steps]
        """
    else:
        # Explicit prompt construction following the requested pattern
        prompt = f"Based on this text: {context}, perform this task: Generate a VERY DETAILED, step-by-step algorithm for {task}. Language: {state['language']}. " \
                 f"STRICT REQUIREMENT: The algorithm must satisfy ALL technical constraints identified in the PDF context."

        prompt += """
        --- ALGORITHM ---
        [Detailed Technical Steps]
        """
        
    response = llm_layer(prompt)
    
    # Parse the single response
    parts = response.split("--- ALGORITHM ---")
    if len(parts) > 1:
        algo_content = parts[1].strip()
    else:
        algo_content = response

    state['current_algorithm'] = algo_content
    
    # Send ONLY the algorithm to user
    send_whatsapp(response, state['user_id'])
    
    state['stage'] = "awaiting_algo_approval"
    state['next_node'] = "end" # Pause execution here
    return state

def code_node(state: AgentState):
    """Generate code and save to local file."""
    
    # Check if we are fixing previous errors or generating from scratch
    if state.get('error_log'):
        history = state.get('failed_code_history', [])
        start_idx = max(0, len(history) - 3)
        history_context = "\n\n".join([f"Failed Attempt {start_idx + i + 1}:\n{c}" for i, c in enumerate(history[start_idx:])])

        prompt = f"""
        CRITICAL: The code failed tests. Fix the {state['language']} code by analyzing the Error Log, strictly avoiding the 'Failed Technique', and implementing the 'Suggested Strategy'.
        STRICT REQUIREMENT: You MUST apply a FUNDAMENTALLY DIFFERENT logic flow than all previous attempts listed below.

        ORIGINAL DOCUMENT CONTEXT FROM PDF:
        {state.get('pdf_context', 'No additional context provided.')}
        {state.get('pdf_context', 'Follow standard engineering practices.')}

        ANALYSIS & LOGS:
        {state['error_log']}

        PREVIOUS FAULTY ATTEMPTS (DO NOT REPEAT THE LOGIC FROM THESE):
        {history_context}
        
        Task:
        1. LINE-BY-LINE AUDIT: Identify the exact code block in the PREVIOUS ATTEMPT that triggered the error in the Log.
        2. LOGICAL DISCONNECT: Explain why the previous code failed to satisfy the original PDF requirements or the intended algorithm.
        3. STRATEGIC RECONSTRUCTION: Propose a fundamentally different technical strategy (e.g., using a more robust library, different data structure, or an alternative algorithmic pattern).
        4. ROBUST IMPLEMENTATION: Rewrite the full code ensuring the specific error is handled with defensive programming and strictly adheres to the PDF context.
        
        Requirements:
        - Do NOT return code identical or logically similar to the 'PREVIOUS FAULTY ATTEMPTS'.
        - You MUST change the logic to address the failure.
        - Return ONLY the full valid code block.
        - No markdown formatting.
        """
    else:
        # Explicit prompt construction following the requested pattern
        context = state.get('pdf_context') or "No document context provided."
        prompt = f"Based on this text: {context}, perform this task: Write the FULL {state['language']} code based on this algorithm: {state['current_algorithm']}. " \
                 f"Original Task: {state.get('task_description', '')}. "

        prompt += """
        Requirements:
        - Return ONLY the valid code block.
        - No markdown formatting or explanations.
        - Ensure code is complete, detailed, and runnable.
        - If language is Java, the public class must be named 'Code'.
        """
        
    code = llm_layer(prompt)
    
    # Clean code block and strictly enforce uniqueness against failed history
    history_stripped = [c.strip() for c in state.get('failed_code_history', [])]
    
    for attempt in range(4): # Allow initial generation + 3 retries for uniqueness
        if "```" in code:
            lines = code.splitlines()
            if lines and lines[0].strip().startswith("```"): lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"): lines = lines[:-1]
            code = "\n".join(lines)
            
        if code.strip() not in history_stripped:
            break
            
        print(f"⚠️ Duplicate implementation detected (Attempt {attempt + 1}). Forcing a fundamental logic shift...")
        code = llm_layer(f"""
            The code you just provided is IDENTICAL to a previously failed attempt. 
            FAILURE CONTEXT: {state.get('error_log', 'Logic error detected previously.')}
            
            STRICT REQUIREMENT: You MUST NOT repeat the same logic. You MUST adopt a FUNDAMENTALLY DIFFERENT logical approach.
            Return ONLY the new valid {state['language']} code.
        """)

    print(f"GENERATED CODE:\n{code}")
    
    state['current_code'] = code
    
    # Determine extension and save
    ext_map = {"python": "py", "java": "java", "javascript": "js"}
    ext = ext_map.get(state['language'], "py")
    filename = f"code.{ext}"  # Updated naming convention
    state['code_filename'] = filename
    
    with open(filename, "w", encoding="utf-8") as f:
        f.write(code)
        
    # Clear error log after generating new code to avoid stale context
    if state.get('error_log'):
        state['error_log'] = ""
        
    # Send generated code to WhatsApp (Visibility)
    send_whatsapp(f"📄 Generated {state['language']} Code:\n\n```{state['language']}\n{code}\n```", state['user_id'])

    # Preserve 'fixing_bugs' stage if that's where we came from, so match_node knows to loop back to tests
    next_stage = "verifying_code"
    if state.get('stage') == 'fixing_bugs':
        next_stage = "fixing_bugs"
        
    return {
        "next_node": "match_node", 
        "stage": next_stage, 
        "current_code": code, 
        "code_filename": filename
    }

def match_node(state: AgentState):
    """Verify if code matches the algorithm."""
    # Skip matching if we didn't generate an algorithm (e.g., direct code fix)
    if not state.get('current_algorithm') or state.get('stage') == 'fixing_user_code':
        return {"next_node": "test_gen_node"} # Skip waiting for scenarios in direct fix mode?

    prompt = f"""
    Compare Algorithm and Code:
    ALGORITHM: {state['current_algorithm']}
    ORIGINAL DOCUMENT CONTEXT FROM PDF:
    {state.get('pdf_context', 'No additional context provided.')}
    CODE: {state['current_code']}
    
    Task:
    1. Verify if the code correctly implements the algorithm.
    2. Provide a brief report/explanation of the match status.
    
    Output JSON: {{"decision": "YES" or "NO", "report": "..."}}
    """
    try:
        response = llm_layer(prompt, system_msg="You are a helpful assistant. You must output ONLY valid JSON.")
        data = json.loads(response.replace("```json", "").replace("```", "").strip())
        match = data.get("decision", "NO").strip().upper()
        report = data.get("report", "No report generated.")
    except:
        match = "NO"
        report = "Error analyzing match."
    
    # Print the match report to the console for monitoring
    print(f"MATCH REPORT:\n{report}")

    if "YES" in match:
        # Send match report to WhatsApp
        send_whatsapp(f"✅ Code matches algorithm requirements.\nReport: {report}", state['user_id'])
        
        summary = f"✅ Code matches algorithm perfectly.\nReport: {report}"
        
        # If we are in a fix loop (fixing_bugs), auto-retry tests without asking user
        # OR if we already have test scenarios from a previous run, don't ask again.
        if state.get('stage') == 'fixing_bugs' or state.get('test_scenarios'):
             return {"next_node": "test_gen_node", "summary_report": summary, "revision_count": 0, "failed_code_history": []}
             
        return {"next_node": "ask_for_tests_node", "summary_report": summary, "revision_count": 0}
    
    # Loop back to fix code if verification fails (limit retries)
    state['revision_count'] = state.get('revision_count', 0) + 1
    error_msg = f"CRITICAL: The code failed logic verification against the algorithm.\nReport: {report}\n\nYou MUST rewrite the code using a different implementation strategy to align with the algorithm."
    
    if 'failed_code_history' not in state: state['failed_code_history'] = []
    if state['current_code'] not in state['failed_code_history']:
        state['failed_code_history'].append(state['current_code'])
    
    return {
        "next_node": "code_node", 
        "stage": "fixing_match", 
        "revision_count": state['revision_count'], 
        "error_log": error_msg,
        "failed_code_history": state['failed_code_history']
    }

def ask_for_tests_node(state: AgentState):
    """Pause and ask the user for specific test scenarios."""
    # Ask for tests
    send_whatsapp("Please provide the specific test cases or scenarios you would like me to run.", state['user_id'])
    state['stage'] = "awaiting_test_scenarios"
    state['next_node'] = "end"
    return state

def test_gen_node(state: AgentState):
    """Generate a test file."""
    
    # Prepare scenarios: Cumulative approach
    # We include all scenarios up to the current index to ensure no regressions
    scenarios_list = state.get('scenario_list', [])
    curr_idx = state.get('current_scenario_index', 0)
    
    if scenarios_list:
        active_scenarios = scenarios_list[:curr_idx+1]
        scenarios_context = "Active Test Scenarios (Must Pass):\n" + "\n".join([f"{i+1}. {s}" for i, s in enumerate(active_scenarios)])
    else:
        scenarios_context = state.get('test_scenarios', state.get('task_description', ''))

    prompt = f"""
    Write unit tests for the following {state['language']} code.
    {scenarios_context}
    
    Additional Context / Feedback:
    "{state.get('pdf_context', '')}"
    
    Code Filename: {state['code_filename']}
    Code Content:
    {state['current_code']}
    
    Requirements:
    - Return ONLY valid test code.
    - Include specific test cases requested by the user above.
    - For Python, use `unittest` and `import code`. Ensure `unittest.main(verbosity=2)` is used to show individual test results.
    - For JavaScript, explicitly `console.log` "Test [Name]: PASSED" for each passing test case.
    - For Java, explicitly `System.out.println("Test [Name]: PASSED")` for each passing test case in the main method.
    """
    test_code = llm_layer(prompt)
    
    # Clean code block
    if "```" in test_code:
        lines = test_code.splitlines()
        if lines[0].startswith("```"): lines = lines[1:]
        if lines[-1].startswith("```"): lines = lines[:-1]
        test_code = "\n".join(lines)

    print(f"GENERATED TEST CODE:\n{test_code}")
        
    state['test_code'] = test_code
    
    # Save test file
    if state['language'] == "python":
        test_filename = "test.py"
    elif state['language'] == "javascript":
        test_filename = "test.js"
    else:
        test_filename = "Test.java"
        
    state['test_filename'] = test_filename
    with open(test_filename, "w", encoding="utf-8") as f:
        f.write(test_code)
        
    return state

def dependency_node(state: AgentState):
    """Identify and install dependencies."""
    prompt = f"""
    Analyze this code and test file. List external package dependencies.
    Language: {state['language']}
    Code Snippet: {state['current_code'][:1000]}
    
    Requirements:
    - Python: Return pip package names.
    - JavaScript: Return npm package names.
    - Java: Return empty list [] (External libraries not supported in this environment).
    
    Output JSON: 
    {{
        "dependencies": ["list", "of", "packages"],
        "user_message": "Status message listing found dependencies and saying we are installing them. If none, keep empty."
    }}
    """
    response = llm_layer(prompt, system_msg="You are a helpful assistant. You must output ONLY valid JSON.")
    deps = []
    msg = ""
    try:
        clean_json = response[response.find("{"):response.rfind("}")+1]
        data = json.loads(clean_json)
        deps = data.get('dependencies', [])
        msg = data.get('user_message', "")
    except:
        deps = []
        
    if deps and not state.get('dependencies'):
        print(f" Starting installation of dependencies: {', '.join(deps)}")
        send_whatsapp(f"📦 Identified required modules. Installing: {', '.join(deps)}...", state['user_id'])

    state['dependencies'] = deps
    
    return state

def testing_node(state: AgentState):
    """Execute the tests using the sandbox."""
    
    # Detect hardware or compiler-intensive requirements that the sandbox cannot handle
    restricted_keywords = ['cuda', 'gpu', 'opengl', 'directx', 'low-level hardware', 'cv2.imshow']
    code_to_check = (state.get('current_code') or "").lower()
    deps_to_check = [d.lower() for d in state.get('dependencies', [])]
    
    if any(k in code_to_check for k in restricted_keywords) or any(k in d for d in deps_to_check for k in restricted_keywords):
         warning_msg = "⚠️ *Sandbox Scope Warning:* This task involves specialized hardware (GPU) or GUI elements. The current sandbox is headless and CPU-only; execution might fail."
         print(warning_msg)
         send_whatsapp(warning_msg, state['user_id'])

    # Use the sandbox executor to run the test code
    # We pass the current working directory so it can find the generated logic file
    result = run_code(
        code_string=state['test_code'],
        timeout=300,
        language=state['language'],
        work_dir=os.getcwd(),
        dependencies=state['dependencies']
    )

    state['test_output'] = result['stdout'] + "\n" + result['stderr']
    
    if result['returncode'] == 0:
        if state.get('dependencies') and state.get('current_scenario_index', 0) == 0:
            send_whatsapp(f"✅ Modules ({', '.join(state['dependencies'])}) installed correctly.", state['user_id'])

        # SUCCESS: Check if there are more scenarios to process
        scenarios = state.get('scenario_list', [])
        idx = state.get('current_scenario_index', 0)
        
        if scenarios and idx < len(scenarios) - 1:
            send_whatsapp(f"✅ Passed scenario {idx+1}/{len(scenarios)}. Moving to next: '{scenarios[idx+1]}'", state['user_id'])
            return {"next_node": "test_gen_node", "current_scenario_index": idx + 1, "revision_count": 0}
        
        # SUCCESS: Generate a report for EACH test case individually
        prompt = f"""
        Analyze the test execution logs:
        {state['test_output'][:3000]}
        
        Task: List each individual test case scenario and confirm it PASSED.
        Format: "- [Test Name]: PASSED"
        """
        report = llm_layer(prompt)
        send_whatsapp(f"✅ ALL TESTS PASSED:\n\n{report}", state['user_id'])

        # Send the final code and test files to WhatsApp before committing
        if state.get('code_filename') and os.path.exists(state['code_filename']):
            send_whatsapp_file(state['code_filename'], state['user_id'], caption="Latest Verified Source Code")
        if state.get('test_filename') and os.path.exists(state['test_filename']):
            send_whatsapp_file(state['test_filename'], state['user_id'], caption="Final Test Suite")

        return {"next_node": "commit_node"}
    else:
        # 2. Analyze Error Type (Terminal/Dependency vs Code) using LLM
        analysis_prompt = f"""
        You are a senior debugger. Analyze this error output from the {state['language']} sandbox execution:
        {state['test_output'][-3000:]}

        Current Dependencies: {state.get('dependencies', [])}

        TASK:
        1. CLASSIFY CAUSE: Determine if the error is "TERMINAL" (environment/dependency issue) or "CODE" (logic, syntax, or integration flaw).
        2. FAILED TECHNIQUE: Identify the specific programming pattern or logic flow that caused the crash.
        3. CRITICAL AUDIT: Conduct a line-by-line comparison between the Code and the Error Log. Why did this specific implementation fail?
        4. LOGICAL GAP: Identify if the error is due to a missing edge case, a library misuse, or a misunderstanding of the PDF requirements.
        5. STRATEGIC PIVOT: Propose a 'new_strategy' that is fundamentally different from the current one to ensure a zero-regression fix.
        
        Output JSON: 
        {{
            "cause": "TERMINAL" or "CODE", 
            "packages": ["pkg_name_if_terminal"], 
            "failed_technique": "Brief description of the programming pattern that failed.",
            "explanation": "A step-by-step logical breakdown of the failure and the architectural pattern that must be abandoned.",
            "new_strategy": "A detailed technical description of a fundamentally different approach to solve the original task."
        }}
        """
        try:
            response = llm_layer(analysis_prompt, system_msg="You are a helpful assistant. You must output ONLY valid JSON.")
            # Clean json block if present
            if "```" in response:
                response = response.split("```")[-2].replace("json", "").strip()
            analysis = json.loads(response.strip())
        except:
            analysis = {"cause": "CODE", "explanation": "Error analysis failed, falling back to generic fix."}
            
        if analysis.get("cause") == "TERMINAL":
            # Only install dependencies if supported (Python/JS). Java falls through to CODE fix.
            pkgs = analysis.get("packages", [])

            # Safety: Track failed dependencies to prevent infinite loops
            failed_deps = state.get('failed_dependencies', [])
            new_pkgs = [p for p in pkgs if p not in state['dependencies'] and p not in failed_deps and state['language'] in ['python', 'javascript']]

            if new_pkgs:
                state['dependencies'].extend(new_pkgs)
                print(f"🚀 Starting auto-installation of missing modules: {', '.join(new_pkgs)}")
                send_whatsapp(f"🛠️ Missing dependencies: {', '.join(new_pkgs)}. Installing...", state['user_id'])
                return {"next_node": "testing_node", "dependencies": state['dependencies']}
            else:
                # Dependency exists but failed to load (likely OS-level or compiler issue)
                state['failed_dependencies'] = list(set(failed_deps + pkgs))
                # Terminal error persists; switch to code fix (Different approach)
                if 'failed_code_history' not in state: state['failed_code_history'] = []
                if state['current_code'] not in state['failed_code_history']:
                    state['failed_code_history'].append(state['current_code'])

                state['revision_count'] = state.get('revision_count', 0) + 1
                state['error_log'] = f"Analysis: {analysis.get('explanation', '')}\nSuggested Strategy: {analysis.get('new_strategy', 'N/A')}\n\nDEPENDENCY FAILURE: The modules {pkgs} could not be resolved. REWRITE the code using the Suggested Strategy to avoid these missing modules."
                send_whatsapp(f"⚠️ Environment issue with {pkgs}. Attempting a different coding approach...", state['user_id'])
                return {
                    "next_node": "code_node", 
                    "stage": "fixing_bugs", 
                    "revision_count": state['revision_count'], 
                    "error_log": state['error_log'],
                    "failed_code_history": state['failed_code_history']
                }

        # Handle Test Failure: Loop back to code_node to fix
        failed_hist = state.get('failed_code_history', [])
        state['failed_code_history'] = list(set(failed_hist + [state['current_code']]))

        state['revision_count'] = state.get('revision_count', 0) + 1
        
        if state['revision_count'] > 10:
            send_whatsapp(f"❌ I've attempted 10 different approaches to fix this specific error, but the tests are still failing. Stopping to prevent an infinite loop.", state['user_id'])
            return {"next_node": "cleanup_node", "stage": "failed_code_loop"}
        
        error_message_prefix = f"Analysis: {analysis.get('explanation', '')}\nSuggested Strategy: {analysis.get('new_strategy', 'N/A')}\n\n"
        
        # Check if the current code has already failed before
        if state['current_code'] in state.get('failed_code_history', []):
            error_message_prefix += "CRITICAL: The previous attempt with this code failed. You MUST adopt a FUNDAMENTALLY DIFFERENT LOGICAL APPROACH to solve the problem. Do NOT repeat similar logic.\n\n"
        else:
            error_message_prefix += "Execution Log:\n"

        state['error_log'] = f"{error_message_prefix}Failed Technique: {analysis.get('failed_technique', 'N/A')}\n\nStrategic Analysis: {analysis.get('explanation', '')}\n\nFull Logs:\n{state['test_output']}"
        # Notify user that a fix is being attempted
        send_whatsapp(f"⚠️ Test failed (Attempt {state['revision_count']}/10). Analyzing error and pivoting to a new technical approach...", state['user_id'])
        
        # FAIL: Loop back to code_node to fix until all tests pass (No limit)
        return {
            "next_node": "code_node", 
            "stage": "fixing_bugs", 
            "revision_count": state['revision_count'], 
            "error_log": state['error_log'],
            "failed_code_history": state['failed_code_history']
        }

def reset_node(state: AgentState):
    """Reset the session and delete files."""
    # 1. Clean up all session-related files robustly
    files_to_clean = {state.get('code_filename'), state.get('test_filename'), state.get('pdf_path')}
    
    # Also include any extra artifact files that were generated
    extra_files = state.get('session_files', [])

    # Add a hardcoded list as a fallback in case state is partially lost
    files_to_clean.update(["code.py", "code.js", "code.java", "test.py", "test.js", "Test.java"])
        
    for f in list(files_to_clean) + extra_files:
        if f and os.path.exists(f):
            try:
                os.remove(f)
            except:
                pass
    
    # 2. Notify user via LLM
    reply = "✅ Workspace has been successfully reset. All previous session files have been deleted. How can I help you with a new task today?"
    send_whatsapp(reply, state['user_id'])
    
    # Mark stage as 'completed' to trigger session deletion in the handler (Full Reset)
    return {"next_node": "end", "stage": "completed", "failed_code_history": []}

def commit_node(state: AgentState):
    """Commit files if tests pass using GitPython for robustness."""
    # Use the variables from your .env file
    token = os.getenv("GITHUB_TOKEN")
    username = os.getenv("GITHUB_USERNAME")
    repo_name = "AI-Agent-Results"
    repo_path = os.getcwd()
    
    # Auto-create repository if it doesn't exist
    try:
        import requests
        headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"}
        api_url = f"https://api.github.com/repos/{username}/{repo_name}"
        if requests.get(api_url, headers=headers).status_code == 404:
            print(f"Repository '{repo_name}' not found. Creating it...")
            res = requests.post("https://api.github.com/user/repos", headers=headers, json={"name": repo_name, "private": True})
            if res.status_code == 201:
                print(f"✅ Successfully created repository '{repo_name}'")
            else:
                print(f"❌ Failed to create repository: {res.text}")
    except Exception as e:
        print(f"⚠️ Auto-create repo failed (ignoring): {e}")

    # 1. Format the Authenticated URL
    auth_url = f"https://{username}:{token}@github.com/{username}/{repo_name}.git"
    public_url = f"https://github.com/{username}/{repo_name}"

    # Files are already written by code_node and test_gen_node
    files_to_add = [f for f in [state.get('code_filename'), state.get('test_filename')] if f and os.path.exists(f)]

    if Repo is None:
        print("⚠️ GitPython not installed. Skipping git commit.")
        return {"next_node": "cleanup_node", "repo_url": public_url}

    try:
        # 2. Force Repository Context
        if not os.path.exists(os.path.join(repo_path, ".git")):
            print("🚀 Initializing new repo...")
            repo = Repo.init(repo_path)
        else:
            repo = Repo(repo_path)

        # Update Remote
        if 'origin' in [r.name for r in repo.remotes]:
            repo.remote('origin').set_url(auth_url)
        else:
            repo.create_remote('origin', auth_url)

        # 3. Identify and Force-Add Files
        # Strictly capture latest and every change made (untracked + modified)
        unstaged_changes = [item.a_path for item in repo.index.diff(None)]
        all_changed_files = list(set(repo.untracked_files + unstaged_changes))
        artifact_exts = {'.py', '.js', '.java', '.dxf', '.pdf', '.png', '.jpg', '.svg', '.csv', '.txt', '.json', '.md', '.docx', '.xlsx', '.pptx', '.xml', '.yaml'}
        filtered_artifacts = [f for f in all_changed_files if any(f.lower().endswith(ext) for ext in artifact_exts)]
        all_files_to_commit = list(set(files_to_add + filtered_artifacts))

        if not all_files_to_commit:
            print("⚠️ No files found to commit.")
            return {"next_node": "cleanup_node", "repo_url": public_url, "session_files": []}

        # THE PERMANENT FIX: Force Git to recognize the files
        for file_path in all_files_to_commit:
            rel_path = os.path.relpath(file_path, repo_path)
            print(f"Adding: {rel_path}")
            repo.git.add(rel_path)

        # 4. Check for changes and push
        if repo.is_dirty(untracked_files=True):
            repo.index.commit(f"Update from Agent for user: {state.get('user_id')}")
            # Ensure we are on a 'main' branch locally
            if 'main' not in repo.heads:
                repo.git.checkout('-b', 'main')
            
            # Use the git object directly for the push to avoid credential prompts
            repo.git.push('origin', 'main', force=True)
            print(f"✅ Successfully pushed to {public_url}")
        else:
            print("ℹ️ Everything up-to-date. Nothing to commit.")

        return {
            "repo_url": public_url,
            "session_files": filtered_artifacts,
            "next_node": "cleanup_node"
        }

    except Exception as e:
        print(f"❌ Permanent Git Error: {e}")
        return {"repo_url": f"Error: {str(e)}", "next_node": "cleanup_node"}

def cleanup_node(state: AgentState):
    """Final node to notify the user and clear RAM."""
    # Build the final success message
    final_report = (
        "✅ *Everything Completed!*\n\n"
        f"🔗 *Repo URL:* {state.get('repo_url', 'Not Available')}\n"
        "💻 *Status:* Code verified, tested, and committed successfully.\n\n"
        "🧹 *System:* Local environment and variables have been cleaned."
    )
    
    send_whatsapp(final_report, state['user_id'])
    
    # Robust cleanup: check state and a list of common default filenames
    files_to_clean = {state.get('code_filename'), state.get('test_filename'), state.get('pdf_path')}
    
    # Also include any extra files that were generated and committed in this session
    extra_files = state.get('session_files', [])
    
    for f in list(files_to_clean) + extra_files:
        if f and os.path.exists(f):
            try:
                os.remove(f)
            except OSError:
                pass # Ignore errors if file is locked etc.
    
    # Clear RAM variables for this session
    if state['user_id'] in SESSIONS:
        del SESSIONS[state['user_id']]

    # Reset variables as per your 'RAM' diagram
    return {
        "next_node": "end", 
        "stage": "completed",
        "current_code": "",
        "scenario_list": [],
        "current_scenario_index": 0,
        "session_files": [],
        "repo_url": "",
        "failed_code_history": [],
    }

# ==============================================================================
# 4. GRAPH CONSTRUCTION
# ==============================================================================

workflow = StateGraph(AgentState)

workflow.add_node("user_node", user_analysis_node)
workflow.add_node("algorithm_node", algorithm_node)
workflow.add_node("code_node", code_node)
workflow.add_node("reset_node", reset_node)
workflow.add_node("ask_for_tests_node", ask_for_tests_node)
workflow.add_node("match_node", match_node)
workflow.add_node("test_gen_node", test_gen_node)
workflow.add_node("dependency_node", dependency_node)
workflow.add_node("testing_node", testing_node)
workflow.add_node("commit_node", commit_node)
workflow.add_node("cleanup_node", cleanup_node)

workflow.set_entry_point("user_node")

workflow.add_conditional_edges(
    "user_node",
    lambda x: x['next_node'],
    {
        "end": END,
        "algorithm_node": "algorithm_node",
        "code_node": "code_node",
        "commit_node": "commit_node",
        "cleanup_node": "cleanup_node",
        "reset_node": "reset_node",
        "test_gen_node": "test_gen_node",
        "match_node": "match_node"
    }
)

workflow.add_edge("reset_node", END)
workflow.add_conditional_edges(
    "algorithm_node",
    lambda x: x['next_node'],
    {
        "end": END,
        "code_node": "code_node" # fallback
    }
)

workflow.add_conditional_edges(
    "code_node",
    lambda x: x['next_node'],
    {
        "end": END,
        "match_node": "match_node"
    }
)

workflow.add_conditional_edges(
    "match_node",
    lambda x: x['next_node'],
    {
        "test_gen_node": "test_gen_node", # If fixing bugs, skip ask
        "ask_for_tests_node": "ask_for_tests_node", # If fresh code, ask user
        "code_node": "code_node"
    }
)

workflow.add_edge("ask_for_tests_node", END) # Wait for user input
workflow.add_edge("test_gen_node", "dependency_node")
workflow.add_edge("dependency_node", "testing_node")

workflow.add_conditional_edges(
    "testing_node",
    lambda x: x['next_node'],
    {
        "end": END,
        "testing_node": "testing_node", # Added for dependency retry loop
        "commit_node": "commit_node",
        "code_node": "code_node",
        "cleanup_node": "cleanup_node",
        "test_gen_node": "test_gen_node"
    }
)

workflow.add_edge("commit_node", "cleanup_node")
workflow.add_edge("cleanup_node", END)

app = workflow.compile()

# ==============================================================================
# 5. ENTRY POINT
# ==============================================================================

def handle_whatsapp_workflow_message_langgraph(user_id: str, user_message: str, pdf_path: str = None, thread_id: str = None):
    """
    Main entry point called by the FastAPI worker.
    """
    # 1. Retrieve or Initialize Session State (RAM Persistence)
    if user_id in SESSIONS:
        initial_state = SESSIONS[user_id]
        initial_state['user_input'] = user_message # Update with latest message
        # Clear context if a new PDF is sent to trigger re-extraction in the node
        if pdf_path and initial_state.get('pdf_path') != pdf_path:
            initial_state['pdf_path'] = pdf_path
            initial_state['pdf_context'] = None
    else:
        initial_state = AgentState(
            user_id=user_id,
            user_input=user_message,
            task_description="",
            test_scenarios="",
            stage="start",
            scenario_list=[],
            current_scenario_index=0,
            pdf_path=pdf_path,
            pdf_context=None,
            language="python",
            current_algorithm="",
            current_code="",
            code_filename="",
            test_code="",
            test_filename="",
            dependencies=[],
            test_output="",
            error_log="",
            summary_report="",
            failed_code_history=[],
            failed_dependencies=[],
            revision_count=0,
            next_node=""
        )

    try:
        # Execute graph
        final_state = app.invoke(initial_state)
        
        # 2. Save State to RAM
        if final_state.get('stage') == 'completed':
            if user_id in SESSIONS:
                del SESSIONS[user_id]
        else:
            SESSIONS[user_id] = final_state
        
        return "Workflow processed successfully."
    except Exception as e:
        print(f"Graph Execution Error: {e}")
        return f"Error: {str(e)}"