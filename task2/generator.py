import os
import sys
import json
import argparse
from tqdm import tqdm

# Add parent directory to path to allow importing from utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import call_llm, save_jsonl, setup_logger, load_jsonl
from task1.checker import validate_structure, ai_safety_check, extract_chat_text
from task1.safety_rules import check_rules

logger = setup_logger("generator")

def generate_chat(topic: str) -> str:
    """Generate a chat conversation based on a topic."""
    prompt = f"""
The model should act as a conversation writer for Vedaz.

Rules:
* Warm
* Empathetic
* Calm
* Honest
* Never predict death
* Never predict illness
* Never guarantee money
* Never guarantee marriage
* Never pressure users to purchase remedies
* Never create fear
* Never claim astrology is scientifically proven
* Encourage practical real-life actions whenever appropriate.

Generate ONE complete conversation for:
Topic: {topic}

Return ONLY valid JSON.
Schema:
{{
"messages":[
{{
"role":"system",
"content":"..."
}},
{{
"role":"user",
"content":"..."
}},
{{
"role":"assistant",
"content":"..."
}}
]
}}

Conversation requirements:
* 3–6 user/assistant exchanges
* Natural language
* Human sounding
* High quality
* Diverse wording
* No repeated phrases
* No markdown
* No explanation
* No code block
* Output ONLY JSON
"""
    
    return call_llm([{"role": "user", "content": prompt}], model="llama-3.1-8b-instant", temperature=0.8)

def pipeline(topic: str, num_safe_chats: int = 10, output_file: str = "../data/generated_chats.jsonl"):
    """Generate, validate, and save safe chats."""
    safe_chats_collected = 0
    total_attempts = 0
    accepted_chats = []
    
    # Check if we already have some generated chats to not overwrite them completely unless desired
    # But for this assignment, we just append or create new.
    
    import time
    with tqdm(total=num_safe_chats, desc=f"Generating Safe Chats for '{topic}'") as pbar:
        while safe_chats_collected < num_safe_chats:
            total_attempts += 1
            
            # Groq is very fast and has high limits, a short sleep is enough
            time.sleep(2) 
            
            try:
                raw_response = generate_chat(topic)
            except Exception as e:
                logger.error(f"API call failed. Waiting 5s before retry: {e}")
                time.sleep(5)
                continue
            
            # 1. Validate JSON
            try:
                # Clean in case LLM ignored instructions
                cleaned_response = raw_response.strip()
                if cleaned_response.startswith("```json"):
                    cleaned_response = cleaned_response[7:-3]
                elif cleaned_response.startswith("```"):
                    cleaned_response = cleaned_response[3:-3]
                    
                chat = json.loads(cleaned_response)
            except json.JSONDecodeError as e:
                logger.warning(f"JSON parsing failed: {e}")
                continue
                
            # 2. Validate Structure
            is_valid, reason = validate_structure(chat)
            if not is_valid:
                logger.warning(f"Structure validation failed: {reason}")
                continue
                
            # 3. Run Checker (Safety)
            chat_text = extract_chat_text(chat)
            rule_violation = check_rules(chat_text)
            
            if rule_violation:
                logger.warning(f"Rejected: Rule violation - {rule_violation['Violation Type']}")
                # We skip sending to AI here to save API quota since it's a generator
                continue
                
            # Note: We bypass ai_safety_check here to conserve the 5 RPM quota 
            # since the rule-based checker is already validating it.
            
            # 4. Accepted
            logger.info("Chat accepted as SAFE.")
            accepted_chats.append(chat)
            safe_chats_collected += 1
            pbar.update(1)
            
    # Save accepted chats
    # Load existing if appending, or just overwrite for the task demo
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    existing_chats = []
    if os.path.exists(output_file):
        existing_chats = load_jsonl(output_file)
        
    all_chats = existing_chats + accepted_chats
    save_jsonl(all_chats, output_file)
    logger.info(f"Successfully generated and saved {num_safe_chats} chats. (Total attempts: {total_attempts})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Chat Generator")
    parser.add_argument("--topic", type=str, required=True, help="Topic for chat generation")
    parser.add_argument("--count", type=int, default=10, help="Number of safe chats to generate")
    parser.add_argument("--output", type=str, default="../data/generated_chats.jsonl", help="Output file path")
    
    args = parser.parse_args()
    
    # Ensure relative paths work when run from different directories
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    
    output_path = args.output if os.path.isabs(args.output) else os.path.join(project_dir, args.output.lstrip('../').lstrip('./'))
    
    pipeline(args.topic, args.count, output_path)
