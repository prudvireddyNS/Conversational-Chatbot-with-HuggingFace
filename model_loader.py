"""
Model loading and text generation pipeline setup.
"""

import torch
from transformers import pipeline, set_seed
import config
from utils import logger
from typing import List, Dict


class ModelLoader:
    """
    Handles loading and managing the text generation model.
    """
    
    def __init__(self, model_name: str = config.DEFAULT_MODEL, seed: int = config.SEED):
        """
        Initialize model loader.
        
        Args:
            model_name: HuggingFace model identifier
            seed: Random seed for reproducibility
        """
        self.model_name = model_name
        self.seed = seed
        self.generator = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        logger.info(f"ModelLoader initialized with device: {self.device}")
        
        # Set seed for reproducibility
        set_seed(seed)
    
    def load_model(self) -> bool:
        """
        Load the text generation model.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Loading model: {self.model_name}...")
            
            self.generator = pipeline(
                "text-generation",
                model=self.model_name,
                device=0 if self.device == "cuda" else -1,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            logger.info(f"Model loaded successfully on {self.device}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    # def generate(self, prompt: str, max_tokens: int = None, persona: str = "default") -> str:
    #     """
    #     Generate text response from prompt.
        
    #     Args:
    #         prompt: Input prompt
    #         max_tokens: Maximum tokens to generate
    #         persona: Persona preset for generation parameters
            
    #     Returns:
    #         Generated text
    #     """
    #     if self.generator is None:
    #         logger.error("Model not loaded. Call load_model() first.")
    #         return ""
        
    #     # Get persona-specific max tokens if not specified
    #     if max_tokens is None:
    #         max_tokens = config.PERSONAS.get(persona, config.PERSONAS["default"])["max_tokens"]
        
    #     try:
    #         # Generate with configured parameters
    #         result = self.generator(
    #             prompt,
    #             max_new_tokens=max_tokens,
    #             temperature=config.TEMPERATURE,
    #             top_p=config.TOP_P,
    #             top_k=config.TOP_K,
    #             do_sample=config.DO_SAMPLE,
    #             pad_token_id=self.generator.tokenizer.eos_token_id,
    #             truncation=True
    #         )
            
    #         # Extract only the newly generated text
    #         generated_text = result[0]["generated_text"]
            
    #         # Remove the input prompt from output
    #         if generated_text.startswith(prompt):
    #             response = generated_text[len(prompt):].strip()
    #         else:
    #             response = generated_text.strip()
            
    #         # Clean up response - extract only bot's reply
    #         if config.BOT_PREFIX in response:
    #             response = response.split(config.BOT_PREFIX)[-1].strip()
            
    #         # Remove any trailing user prompts
    #         if config.PROMPT_PREFIX in response:
    #             response = response.split(config.PROMPT_PREFIX)[0].strip()
            
    #         logger.debug(f"Generated response: {response[:50]}...")
    #         return response

           
        # except Exception as e:
        #     logger.error(f"Generation failed: {e}")
        #     return "I apologize, but I encountered an error generating a response."
    
    def generate(self, prompt_context: List[Dict], persona: str = "default") -> str:
        """
        Generate text response from conversation history.
        
        Args:
            prompt_context: The conversation history from ChatMemory
            persona: Persona preset for generation parameters
            
        Returns:
            Generated text
        """
        if self.generator is None:
            logger.error("Model not loaded. Call load_model() first.")
            return ""
        
        # --- MODIFIED PART ---
        # 1. Build the prompt using the new function and pass the tokenizer
        from utils import build_prompt # Import it locally to avoid circular dependency issues
        prompt = build_prompt(prompt_context, self.generator.tokenizer, persona)

        # 2. Get persona-specific max tokens
        max_tokens = config.PERSONAS.get(persona, config.PERSONAS["default"])["max_tokens"]
        
        try:
            # Generate with configured parameters
            result = self.generator(
                prompt,
                max_new_tokens=max_tokens,
                temperature=config.TEMPERATURE,
                top_p=config.TOP_P,
                top_k=config.TOP_K,
                do_sample=config.DO_SAMPLE,
                pad_token_id=self.generator.tokenizer.eos_token_id,
                truncation=True
            )
            
            # The pipeline now correctly extracts only the newly generated text.
            # We can simplify the post-processing.
            response = result[0]["generated_text"][len(prompt):].strip()
            
            logger.debug(f"Generated response: {response[:50]}...")
            return response
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return "I apologize, but I encountered an error generating a response."

    def get_model_info(self) -> dict:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "device": self.device,
            "seed": self.seed,
            "loaded": self.generator is not None
        }
    
    def unload_model(self):
        """Unload model to free memory."""
        if self.generator is not None:
            del self.generator
            self.generator = None
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            logger.info("Model unloaded")