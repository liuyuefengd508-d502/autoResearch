import os
import sys
import re
from openai import OpenAI

# ---------------------------------------------------------
# Configuration (OpenAI Proxy)
# ---------------------------------------------------------
api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    print("Error: OPENAI_API_KEY environment variable not found!")
    print("Please run: setx OPENAI_API_KEY \"your_key\" and restart your terminal.")
    sys.exit(1)

# Connect to the custom provider
client = OpenAI(
    api_key=api_key,
    base_url="http://shareapi.cloud/v1"  # Standard OpenAI proxy suffix
)

MODEL_NAME = "gpt-5.4"

def read_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()

def write_file(filepath, content):
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)

def extract_code_block(text):
    pattern = r"```(?:python)?\s+(.*?)\s+```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()

def main():
    print(f"Agent booting up... (Model: {MODEL_NAME} @ shareapi.cloud)")
    try:
        train_code = read_file("train.py")
        program_instructions = read_file("program.md")
    except FileNotFoundError as e:
        print(f"Error: Missing essential files - {e}")
        sys.exit(1)

    # Read the latest logs to provide error feedback
    log_feedback = ""
    try:
        if os.path.exists("nas_scores.log"):
            with open("nas_scores.log", "rb") as f:
                raw_bytes = f.read()
            
            # The log file is a mix of UTF-8 and UTF-16LE because of PowerShell Tee-Object!
            log_text = raw_bytes.decode("utf-8", errors="ignore").replace("\x00", "")
            
            logs = log_text.split("[=======")
            if len(logs) > 1:
                last_log = logs[-1] # Get the output of the most recent generation
                if "Traceback" in last_log or "Error:" in last_log or "Exception:" in last_log:
                    log_feedback = f"\nCRITICAL FEEDBACK FROM LAST RUN:\nThe previous architecture crashed with the following error:\n<error_log>\n{last_log[-2000:]}\n</error_log>\nYOU MUST FIX THIS PYTHON BUG IN YOUR NEW CODE!\n"
    except Exception as e:
        pass

    prompt = f"""
You are an elite AI researcher conducting a Neural Architecture Search (NAS) for an End-to-End vertical Mongolian OCR task.

Here are your overarching instructions and domain guidelines:
<instructions>
{program_instructions}
</instructions>

Here is the current state of the architecture:
<train.py>
{train_code}
</train.py>
{log_feedback}
Your task is to analyze the codebase and introduce ONE elegant, creative architectural mutation (e.g., modifying the ConvBlock, Attention, pooling, or STN logic) to improve the combined F-Measure and Word Accuracy. 
If there is a CRITICAL FEEDBACK error log, your primary priority is to fix the Python bug causing the crash! Make sure you do not hallucinate missing imports or incorrect function signatures.

CRITICAL INSTRUCTIONS:
1. DO NOT APPEND YOUR NEW CODE TO THE OLD CODE! You must COMPLETELY REPLACE the old code. 
2. DO NOT output the original code and then the new code. The markdown block must contain EXACTLY ONE complete, clean, runnable PyTorch script without any duplicated classes or functions.
3. Your code MUST NOT exceed 250 lines. Keep it extremely concise.
4. DO NOT change `make_dataloader()` unpacking. It returns exactly ONE dataloader: `train_loader = make_dataloader(split="train")`.

Return ONLY the full, updated contents of train.py enclosed in a markdown python code block. Do not include any other explanations outside the code block.
"""

    import requests
    import json

    print("Calling LLM to mutate architecture... (This might take 10-30 seconds)")
    try:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": "You are an elite coding AI."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.7,
            "stream": True  # Force streaming to bypass proxy bug
        }
        
        resp = requests.post("http://shareapi.cloud/v1/chat/completions", headers=headers, json=payload, stream=True, timeout=120)
        
        raw_text = ""
        for line in resp.iter_lines():
            if line:
                line_str = line.decode('utf-8')
                if line_str.startswith("data: ") and line_str != "data: [DONE]":
                    try:
                        chunk = json.loads(line_str[6:])
                        if "choices" in chunk and len(chunk["choices"]) > 0:
                            delta = chunk["choices"][0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                raw_text += content
                    except json.JSONDecodeError:
                        pass
        
        if not raw_text:
            print(f"Warning: Model {MODEL_NAME} returned empty content even with streaming.")
            print("Retrying...")
            sys.exit(1)
            
        new_code = extract_code_block(raw_text)
        
        # Extremely basic sanity check to ensure it's actually code
        if "import torch" not in new_code:
            print("Warning: LLM returned invalid code. Aborting this generation.")
            sys.exit(1)
            
        write_file("train.py", new_code)
        print("Mutation successful! train.py has been overwritten with the new generation.")
        
    except Exception as e:
        print(f"Error during API call: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
