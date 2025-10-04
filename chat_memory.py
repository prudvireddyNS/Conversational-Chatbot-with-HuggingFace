"""
Conversation memory management with sliding window and optional summarization.
"""

from typing import List, Dict, Optional
from datetime import datetime
from collections import deque
import config
from utils import logger, estimate_tokens, format_timestamp


class ChatMemory:
    """
    Manages conversation history with sliding window mechanism.
    """
    
    def __init__(self, window_size: int = config.DEFAULT_WINDOW_SIZE):
        """
        Initialize chat memory.
        
        Args:
            window_size: Number of conversation exchanges to keep
        """
        self.window_size = window_size
        self.history = deque(maxlen=window_size * 2)  # *2 for user+bot pairs
        self.full_history = []  # Keep complete history for saving
        self.summary = None
        logger.info(f"ChatMemory initialized with window size: {window_size}")
    
    def add_turn(self, role: str, text: str):
        """
        Add a conversation turn to memory.
        
        Args:
            role: Either 'user' or 'bot'
            text: The message text
        """
        turn = {
            "role": role,
            "text": text.strip(),
            "timestamp": format_timestamp()
        }
        
        self.history.append(turn)
        self.full_history.append(turn)
        
        logger.debug(f"Added {role} turn: {text[:50]}...")
    
    def get_context(self, include_summary: bool = False) -> List[Dict]:
        """
        Get current conversation context for prompt building.
        
        Args:
            include_summary: Whether to prepend summary if available
            
        Returns:
            List of conversation turns
        """
        context = list(self.history)
        
        # Optionally prepend summary
        if include_summary and self.summary:
            context.insert(0, {
                "role": "system",
                "text": f"Summary of earlier conversation: {self.summary}",
                "timestamp": ""
            })
        
        return context
    
    def set_window_size(self, new_size: int):
        """
        Update the sliding window size.
        
        Args:
            new_size: New window size (number of exchanges)
        """
        if new_size < config.MIN_WINDOW_SIZE or new_size > config.MAX_WINDOW_SIZE:
            logger.warning(f"Invalid window size: {new_size}. Must be between {config.MIN_WINDOW_SIZE} and {config.MAX_WINDOW_SIZE}")
            return False
        
        old_size = self.window_size
        self.window_size = new_size
        
        # Create new deque with updated size
        old_history = list(self.history)
        self.history = deque(old_history, maxlen=new_size * 2)
        
        logger.info(f"Window size changed from {old_size} to {new_size}")
        return True
    
    def estimate_context_tokens(self) -> int:
        """
        Estimate total tokens in current context.
        
        Returns:
            Estimated token count
        """
        total_text = " ".join(turn["text"] for turn in self.history)
        return estimate_tokens(total_text)
    
    def generate_summary(self, model_generator) -> str:
        """
        Generate a summary of older conversation turns (optional feature).
        
        Args:
            model_generator: The text generation model
            
        Returns:
            Summary text
        """
        if len(self.full_history) <= self.window_size * 2:
            return ""
        
        # Get turns that are outside current window
        old_turns = self.full_history[:-self.window_size * 2]
        conversation_text = "\n".join(
            f"{turn['role']}: {turn['text']}" for turn in old_turns[-6:]  # Last 3 exchanges
        )
        
        summary_prompt = (
            f"Summarize the following conversation in 1-2 sentences:\n\n"
            f"{conversation_text}\n\nSummary:"
        )
        
        try:
            result = model_generator(
                summary_prompt,
                max_new_tokens=50,
                do_sample=False,
                temperature=0.7
            )
            summary = result[0]["generated_text"].split("Summary:")[-1].strip()
            self.summary = summary
            logger.info(f"Generated summary: {summary[:50]}...")
            return summary
        except Exception as e:
            logger.error(f"Failed to generate summary: {e}")
            return ""
    
    def clear(self):
        """Clear all conversation history."""
        self.history.clear()
        self.full_history.clear()
        self.summary = None
        logger.info("Memory cleared")
    
    def get_full_history(self) -> List[Dict]:
        """
        Get complete conversation history.
        
        Returns:
            Full history list
        """
        return self.full_history.copy()
    
    def display_current_window(self) -> str:
        """
        Format current window for display.
        
        Returns:
            Formatted string of current conversation window
        """
        if not self.history:
            return "No conversation history yet."
        
        lines = [f"\n{'='*60}", f"Current Memory Window (size: {self.window_size})", f"{'='*60}"]
        
        for turn in self.history:
            role = "User" if turn["role"] == "user" else "Bot"
            lines.append(f"[{turn['timestamp']}] {role}: {turn['text']}")
        
        lines.append(f"{'='*60}\n")
        return "\n".join(lines)
    
    def __len__(self):
        """Return number of turns in current window."""
        return len(self.history)