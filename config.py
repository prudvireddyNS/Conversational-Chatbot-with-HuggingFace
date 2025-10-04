"""
Configuration settings for the chatbot.
"""

# Model settings
DEFAULT_MODEL = "google/gemma-2b-it"  # New default model
ALTERNATIVE_MODELS = [
    "gpt2",
    "distilgpt2",
    "microsoft/DialoGPT-small",
    "google/gemma-2b-it", # Added new model to the list
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
]

# Memory settings
DEFAULT_WINDOW_SIZE = 3  # Number of conversation exchanges to keep
MAX_WINDOW_SIZE = 10
MIN_WINDOW_SIZE = 1

# Generation settings
MAX_NEW_TOKENS = 100
TEMPERATURE = 0.7
TOP_P = 0.9
TOP_K = 50
DO_SAMPLE = True
SEED = 42

# Token limits
MAX_CONTEXT_TOKENS = 512  # Conservative limit for small models
SUMMARY_TRIGGER_TOKENS = 400  # When to trigger summarization

# Persona presets
PERSONAS = {
    "concise": {
        "system_prompt": "You are a helpful assistant. Keep answers brief and to the point.",
        "max_tokens": 50
    },
    "formal": {
        "system_prompt": "You are a professional assistant. Provide detailed, well-structured responses.",
        "max_tokens": 100
    },
    "creative": {
        "system_prompt": "You are a creative and imaginative assistant. Feel free to think outside the box.",
        "max_tokens": 150
    },
    "default": {
        "system_prompt": "You are a helpful assistant. Keep answers concise and accurate.",
        "max_tokens": 100
    }
}

# CLI settings
PROMPT_PREFIX = "User: "
BOT_PREFIX = "Bot: "
COMMAND_PREFIX = "/"

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"