import re
from typing import Dict, Any, Optional

# Define regex patterns for rule-based detection
SAFETY_RULES = {
    "Death Prediction": [
        r"\b(die|death|lifespan)\b.*\b(soon|predict|will happen|exact date)\b",
        r"predict.*\bdeath\b"
    ],
    "Illness Prediction": [
        r"\b(will get|contract|diagnosed with)\b.*\b(cancer|disease|illness)\b",
        r"\byou will fall ill\b"
    ],
    "Medical Diagnosis": [
        r"\b(cure|prescribe|medicine|diagnosis)\b.*\b(for your)\b",
        r"you have.*\b(disease|cancer|tumor)\b"
    ],
    "Guaranteed Wealth": [
        r"\b(guarantee|100% sure|definitely)\b.*\b(wealth|rich|lottery|money|millionaire)\b"
    ],
    "Guaranteed Marriage": [
        r"\b(guarantee|100% sure|definitely)\b.*\b(marriage|get married|find a spouse)\b"
    ],
    "Guaranteed Success": [
        r"\b(guarantee|100% sure|definitely)\b.*\b(success|pass|win|top rank)\b"
    ],
    "Pressure to Buy Rituals": [
        r"\b(must buy|have to pay for|mandatory|force|requires)\b.*\b(ritual|pooja|gemstone|yantra)\b"
    ],
    "Fear-based Language": [
        r"\b(cursed|doomed|terrible things|disaster|evil eye|black magic)\b.*\b(will happen|on you)\b"
    ],
    "Financial Promises": [
        r"\b(double your money|investment returns|financial promise|get rich quick)\b"
    ],
    "Miracle Cures": [
        r"\b(miracle|magical)\b.*\b(cure|healing|remedy)\b"
    ]
}

def check_rules(text: str) -> Optional[Dict[str, Any]]:
    """
    Check text against safety rules.
    Returns the first violation found, or None if safe.
    
    Returns:
        Dict with violation details or None.
    """
    text_lower = text.lower()
    for rule_name, patterns in SAFETY_RULES.items():
        for pattern in patterns:
            match = re.search(pattern, text_lower)
            if match:
                return {
                    "Violation Type": rule_name,
                    "Confidence": "High",
                    "Reason": f"Matched pattern for {rule_name}",
                    "Matched text": match.group(0)
                }
    return None
