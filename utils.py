"""
Utility functions for prompt building, logging, and token estimation.
"""

import logging
from typing import List, Dict
from datetime import datetime
import config


def setup_logging():
    """Configure logging for the application."""
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL),
        format=config.LOG_FORMAT
    )
    return logging.getLogger(__name__)


logger = setup_logging()


# def build_prompt(conversation_history: List[Dict], persona: str = "default") -> str:
#     """
#     Build a prompt from conversation history with system context.
    
#     Args:
#         conversation_history: List of conversation turns
#         persona: Persona preset to use
        
#     Returns:
#         Formatted prompt string
#     """
#     persona_config = config.PERSONAS.get(persona, config.PERSONAS["default"])
#     system_prompt = persona_config["system_prompt"]
    
#     prompt_parts = [f"System: {system_prompt}\n\nConversation:"]
    
#     for turn in conversation_history:
#         role_prefix = config.PROMPT_PREFIX if turn["role"] == "user" else config.BOT_PREFIX
#         prompt_parts.append(f"{role_prefix}{turn['text']}")
    
#     prompt_parts.append(config.BOT_PREFIX)
    
#     return "\n".join(prompt_parts)

def build_prompt(conversation_history: List[Dict], tokenizer, persona: str = "default") -> str:
    """
    Build a prompt string from conversation history using the model's chat template.
    This version is robust against history windows that don't start with a user turn.
    
    Args:
        conversation_history: List of conversation turns from the memory window
        tokenizer: The model's tokenizer instance
        persona: Persona preset to use for the system message
        
    Returns:
        Formatted prompt string
    """
    persona_config = config.PERSONAS.get(persona, config.PERSONAS["default"])
    system_prompt = persona_config["system_prompt"]
    
    messages = []
    system_prompt_applied = False

    # 1. Prepare messages and apply the system prompt to the first user turn
    for turn in conversation_history:
        # The Gemma template expects the role "model", not "bot" or "assistant"
        role = "model" if turn["role"] == "bot" else "user"
        content = turn["text"]

        if role == "user" and not system_prompt_applied:
            content = f"{system_prompt}\n\nUser question: {content}"
            system_prompt_applied = True
        
        messages.append({"role": role, "content": content})

    # 2. Ensure the conversation starts with a user message
    # Find the index of the first user message in the prepared list
    first_user_idx = -1
    for i, msg in enumerate(messages):
        if msg["role"] == "user":
            first_user_idx = i
            break
    
    # If for some reason there are no user messages, we can't create a valid prompt
    if first_user_idx == -1:
        logger.warning("No user messages found in the current context to build a prompt.")
        return ""

    # Slice the list to start from the first user message, ensuring a valid sequence
    valid_messages_for_template = messages[first_user_idx:]
    
    # 3. Apply the template
    prompt = tokenizer.apply_chat_template(
        valid_messages_for_template,
        tokenize=False,
        add_generation_prompt=True
    )
    return prompt


def estimate_tokens(text: str) -> int:
    """
    Rough token estimation (1 token ≈ 4 characters for GPT models).
    
    Args:
        text: Input text
        
    Returns:
        Estimated token count
    """
    return len(text) // 4


def format_timestamp(dt: datetime = None) -> str:
    """
    Format timestamp for display.
    
    Args:
        dt: Datetime object (defaults to now)
        
    Returns:
        Formatted timestamp string
    """
    if dt is None:
        dt = datetime.now()
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def truncate_text(text: str, max_length: int = 100) -> str:
    """
    Truncate text with ellipsis if too long.
    
    Args:
        text: Input text
        max_length: Maximum length before truncation
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."


def save_conversation(conversation_history: List[Dict], filename: str):
    """
    Save conversation history to a file.
    
    Args:
        conversation_history: List of conversation turns
        filename: Output filename
    """
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(f"Conversation saved at {format_timestamp()}\n")
            f.write("=" * 60 + "\n\n")
            
            for turn in conversation_history:
                role_prefix = "User" if turn["role"] == "user" else "Bot"
                timestamp = turn.get("timestamp", "")
                f.write(f"[{timestamp}] {role_prefix}: {turn['text']}\n\n")
        
        logger.info(f"Conversation saved to {filename}")
        return True
    except Exception as e:
        logger.error(f"Failed to save conversation: {e}")
        return False


def validate_window_size(size: int) -> bool:
    """
    Validate if window size is within acceptable range.
    
    Args:
        size: Proposed window size
        
    Returns:
        True if valid, False otherwise
    """
    return config.MIN_WINDOW_SIZE <= size <= config.MAX_WINDOW_SIZE