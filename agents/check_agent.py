import re

from llm.azure_openai import get_codex_mini_logic


def verify_algorithm_code_match(algorithm_text, code_text):
    """
    Returns (matched: bool, report: str).
    The report is produced by a strict checker prompt.
    """
    prompt = (
        "Verify whether code matches the algorithm.\n"
        "Respond with this exact format:\n"
        "MATCH: YES or NO\n"
        "REASON: <1-2 lines>\n"
        "FIXES: <bullet-like short lines>\n\n"
        f"Algorithm:\n{algorithm_text}\n\n"
        f"Code:\n{code_text}\n"
    )
    report = (get_codex_mini_logic(prompt) or "").strip()
    matched = bool(re.search(r"(?im)^match:\s*yes\b", report))
    return matched, report
