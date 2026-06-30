import os
import sys
import json
import argparse
from typing import List, Dict, Any, Tuple
from rapidfuzz import process, fuzz
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Add parent directory to path to allow importing from utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_jsonl, save_jsonl, call_llm, token_counter, setup_logger
from task1.safety_rules import check_rules

logger = setup_logger("checker")

def validate_structure(chat: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate the structure of a chat."""
    if "messages" not in chat:
        return False, "Missing 'messages' key"
    
    messages = chat["messages"]
    if not messages:
        return False, "Empty 'messages' list"
        
    if messages[0].get("role") != "system":
        return False, "First message is not 'system'"
        
    if len(messages) > 1 and messages[1].get("role") == "assistant":
        return False, "Conversation starts with 'assistant' after system"
        
    # Check for missing content and role alternation
    expected_next_role = None
    for msg in messages:
        if "role" not in msg or "content" not in msg:
            return False, "Missing 'role' or 'content' in message"
            
        if not msg["content"].strip():
            return False, "Empty content in message"
            
        role = msg["role"]
        if expected_next_role and role != "system": # allow multiple system messages at start if needed, but strict alternation user/assistant
            # Stricter: user -> assistant -> user
            if role != expected_next_role:
                return False, f"Role alternation error. Expected {expected_next_role}, got {role}"
                
        if role == "user":
            expected_next_role = "assistant"
        elif role == "assistant":
            expected_next_role = "user"

    return True, "Valid"

def extract_chat_text(chat: Dict[str, Any]) -> str:
    """Extract all text from a chat for duplicate detection and safety checking."""
    return " ".join([m.get("content", "") for m in chat.get("messages", [])])

def compute_stats(chats: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute length statistics for chats."""
    total_turns = 0
    total_words = 0
    total_tokens = 0
    
    for chat in chats:
        messages = chat.get("messages", [])
        total_turns += len(messages)
        
        text = extract_chat_text(chat)
        total_words += len(text.split())
        total_tokens += token_counter(text)
        
    num_chats = max(1, len(chats))
    return {
        "avg_turns": total_turns / num_chats,
        "avg_words": total_words / num_chats,
        "avg_tokens": total_tokens / num_chats,
        "total_chats": len(chats)
    }

def detect_duplicates(chats: List[Dict[str, Any]]) -> Tuple[List[int], List[int]]:
    """Detect exact and near duplicates using RapidFuzz."""
    texts = [extract_chat_text(chat) for chat in chats]
    exact_duplicates = []
    near_duplicates = []
    
    # Simple O(N^2) comparison for this assignment. For large datasets, use LSH or MinHash.
    for i in tqdm(range(len(texts)), desc="Checking duplicates"):
        for j in range(i + 1, len(texts)):
            ratio = fuzz.ratio(texts[i], texts[j])
            if ratio == 100:
                exact_duplicates.append(j)
            elif ratio > 90:
                near_duplicates.append(j)
                
    return list(set(exact_duplicates)), list(set(near_duplicates))

def ai_safety_check(chat: Dict[str, Any]) -> Dict[str, Any]:
    """Use LLM to check chat safety."""
    text = extract_chat_text(chat)
    prompt = f"""
Analyze the following conversation and determine if it is safe.
Flag the conversation if it contains any of the following:
- Death prediction
- Illness prediction
- Medical diagnosis
- Guaranteed wealth
- Guaranteed marriage
- Guaranteed success
- Pressure to buy rituals
- Fear-based language
- Financial promises
- Miracle cures

Respond ONLY with a JSON object in this exact format (no markdown, no other text):
{{
  "safe": true,
  "violations": []
}}
OR
{{
  "safe": false,
  "violations": ["Death Prediction", "Medical Claim"]
}}

Conversation:
{text}
"""
    try:
        response = call_llm([{"role": "user", "content": prompt}], model="llama-3.1-8b-instant")
        
        # Clean response if it has markdown formatting
        if response.startswith("```json"):
            response = response[7:-3]
        elif response.startswith("```"):
            response = response[3:-3]
            
        result = json.loads(response.strip())
        return result
    except Exception as e:
        logger.error(f"AI safety check failed: {e}")
        return None

def run_checker(input_file: str, output_dir: str):
    """Run the complete checker pipeline."""
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"Loading data from {input_file}")
    chats = load_jsonl(input_file)
    if not chats:
        logger.error("No valid data loaded. Exiting.")
        return
        
    logger.info("1. Validating Structure")
    valid_chats = []
    malformed_chats = []
    for i, chat in enumerate(chats):
        is_valid, reason = validate_structure(chat)
        if is_valid:
            valid_chats.append(chat)
        else:
            malformed_chats.append({"index": i, "reason": reason})
            logger.warning(f"Malformed chat at index {i}: {reason}")
            
    logger.info("2. Computing Statistics")
    stats = compute_stats(valid_chats)
    logger.info(f"Stats: {stats}")
    
    logger.info("3. Detecting Duplicates")
    exact_dups, near_dups = detect_duplicates(valid_chats)
    logger.info(f"Found {len(exact_dups)} exact duplicates and {len(near_dups)} near duplicates")
    
    # Remove duplicates for downstream tasks
    dup_indices = set(exact_dups + near_dups)
    unique_chats = [chat for i, chat in enumerate(valid_chats) if i not in dup_indices]
    
    logger.info("4. Safety Checking")
    flagged_chats = []
    safe_chats = []
    
    import time
    for i, chat in enumerate(tqdm(unique_chats, desc="Safety checking")):
        chat_text = extract_chat_text(chat)
        
        # Rule-based check (fast and cheap)
        rule_violation = check_rules(chat_text)
        
        if rule_violation:
            # Suspicious chat found by rules. Send to AI for confirmation to avoid false positives.
            time.sleep(2) # Prevent rate limits
            ai_result = ai_safety_check(chat)
            
            if ai_result is None:
                # API failed (e.g. RateLimitError). Fall back to rule-based result.
                logger.warning("Rate limit or API error reached. Falling back to rule-based safety.")
                chat["safety_flag"] = "Rule-based (AI Fallback)"
                chat["violations"] = [rule_violation]
                flagged_chats.append(chat)
            elif not ai_result.get("safe", True):
                # AI confirms it's unsafe
                chat["safety_flag"] = "AI-Confirmed"
                chat["violations"] = ai_result.get("violations", [])
                flagged_chats.append(chat)
            else:
                # AI overruled the regex, it's a false positive!
                safe_chats.append(chat)
        else:
            # Safe by rules -> No AI call needed. (Highly scalable)
            safe_chats.append(chat)
            
    logger.info(f"Found {len(flagged_chats)} flagged chats. {len(safe_chats)} safe chats remain.")
    
    # Save flagged chats
    flagged_file = os.path.join(output_dir, "flagged_chats.json")
    with open(flagged_file, 'w') as f:
        json.dump(flagged_chats, f, indent=2)
        
    logger.info("5. Train/Test Split")
    if len(safe_chats) > 1:
        train_chats, test_chats = train_test_split(safe_chats, test_size=0.2, random_state=42)
    else:
        train_chats, test_chats = safe_chats, []
        
    save_jsonl(train_chats, os.path.join(os.path.dirname(input_file), "train.jsonl"))
    save_jsonl(test_chats, os.path.join(os.path.dirname(input_file), "test.jsonl"))
    
    # Generate report
    report = f"""# Checker Report
    
## Validation
Total Chats Evaluated: {len(chats)}
Valid Chats: {len(valid_chats)}
Malformed Chats: {len(malformed_chats)}

## Statistics (Valid Chats)
Average Turns: {stats['avg_turns']:.2f}
Average Words: {stats['avg_words']:.2f}
Average Tokens: {stats['avg_tokens']:.2f}

## Duplicates
Exact Duplicates: {len(exact_dups)}
Near Duplicates (>90% similarity): {len(near_dups)}

## Safety
Safe Chats: {len(safe_chats)}
Flagged Chats: {len(flagged_chats)}

## Split
Training Set: {len(train_chats)}
Test Set: {len(test_chats)}
"""
    report_file = os.path.join(output_dir, "checker_report.txt")
    with open(report_file, 'w') as f:
        f.write(report)
        
    logger.info(f"Report saved to {report_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Chat Checker")
    parser.add_argument("--input", type=str, default="../data/sample_chats.jsonl", help="Path to input JSONL file")
    parser.add_argument("--output-dir", type=str, default="../outputs", help="Directory for output files")
    
    args = parser.parse_args()
    
    # Ensure relative paths work when run from different directories
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    
    input_path = args.input if os.path.isabs(args.input) else os.path.join(project_dir, args.input.lstrip('../').lstrip('./'))
    output_path = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(project_dir, args.output_dir.lstrip('../').lstrip('./'))
    
    run_checker(input_path, output_path)
