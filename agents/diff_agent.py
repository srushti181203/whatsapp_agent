def generate_diff(old_code, new_code):
    # Simplified diff logic
    diff = ""
    for line in new_code.split('\n'):
        diff += f"+ {line}\n"
    return diff