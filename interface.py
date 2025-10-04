#!/usr/bin/env python3
"""
CLI interface for the conversational chatbot.
"""

import argparse
import sys
from datetime import datetime
import config
from model_loader import ModelLoader
from chat_memory import ChatMemory
from utils import logger, build_prompt, save_conversation, validate_window_size


class ChatInterface:
    """
    Command-line interface for the chatbot.
    """
    
    def __init__(self, model_name: str, window_size: int, persona: str = "default"):
        """
        Initialize chat interface.
        
        Args:
            model_name: Model to use
            window_size: Conversation window size
            persona: Initial persona preset
        """
        self.model_loader = ModelLoader(model_name=model_name)
        self.memory = ChatMemory(window_size=window_size)
        self.persona = persona
        self.running = False
        
        logger.info(f"ChatInterface initialized with model={model_name}, window={window_size}, persona={persona}")
    
    def start(self):
        """Start the chat interface."""
        print("\n" + "="*60)
        print("🤖 Conversational Chatbot - HuggingFace CLI")
        print("="*60)
        print(f"Model: {self.model_loader.model_name}")
        print(f"Memory Window: {self.memory.window_size} exchanges")
        print(f"Persona: {self.persona}")
        print("\nType '/help' for available commands")
        print("="*60 + "\n")
        
        # Load model
        if not self.model_loader.load_model():
            print("❌ Failed to load model. Exiting.")
            return
        
        self.running = True
        self.main_loop()
    
    def main_loop(self):
        """Main conversation loop."""
        try:
            while self.running:
                try:
                    user_input = input(config.PROMPT_PREFIX).strip()
                    
                    if not user_input:
                        continue
                    
                    # Handle commands
                    if user_input.startswith(config.COMMAND_PREFIX):
                        self.handle_command(user_input)
                        continue
                    
                    # Process user message
                    self.process_message(user_input)
                    
                except EOFError:
                    print("\n")
                    self.handle_command("/exit")
                    break
                    
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
            self.handle_command("/exit")
    
    # def process_message(self, user_input: str):
    #     """
    #     Process a user message and generate response.
        
    #     Args:
    #         user_input: User's message
    #     """
    #     # Add user turn to memory
    #     self.memory.add_turn("user", user_input)
        
    #     # Build prompt from conversation history
    #     context = self.memory.get_context()
    #     prompt = build_prompt(context, self.persona)
        
    #     # Generate response
    #     print(f"{config.BOT_PREFIX}", end="", flush=True)
    #     response = self.model_loader.generate(prompt, persona=self.persona)
    #     print(response)
        
    #     # Add bot turn to memory
    #     self.memory.add_turn("bot", response)
        
    #     print()  # Empty line for readability

    def process_message(self, user_input: str):
        # ... (add_turn to memory is the same)
        self.memory.add_turn("user", user_input)
        
        # Build prompt from conversation history
        context = self.memory.get_context()
        # The line below is now removed as prompt building is inside generate()
        # prompt = build_prompt(context, self.persona) 
        
        # Generate response
        print(f"{config.BOT_PREFIX}", end="", flush=True)
        # Pass the context list directly, not the pre-built prompt string
        response = self.model_loader.generate(context, persona=self.persona) # <-- CHANGE HERE
        print(response)
        
        # Add bot turn to memory
        self.memory.add_turn("bot", response)
        
        print() # Empty line for readability
    
    def handle_command(self, command: str):
        """
        Handle special commands.
        
        Args:
            command: Command string starting with /
        """
        parts = command[1:].split()
        cmd = parts[0].lower() if parts else ""
        
        if cmd == "exit" or cmd == "quit":
            print("\n👋 Exiting chatbot. Goodbye!\n")
            self.running = False
            
        elif cmd == "help":
            self.show_help()
            
        elif cmd == "history":
            print(self.memory.display_current_window())
            
        elif cmd == "clear":
            self.memory.clear()
            print("✓ Conversation history cleared.\n")
            
        elif cmd == "save":
            if len(parts) > 1:
                filename = parts[1]
            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"session_{timestamp}.txt"
            
            if save_conversation(self.memory.get_full_history(), filename):
                print(f"✓ Conversation saved to {filename}\n")
            else:
                print(f"❌ Failed to save conversation\n")
        
        elif cmd == "set":
            if len(parts) >= 3:
                param = parts[1].lower()
                value = parts[2]
                
                if param == "window":
                    try:
                        new_size = int(value)
                        if self.memory.set_window_size(new_size):
                            print(f"✓ Window size set to {new_size}\n")
                        else:
                            print(f"❌ Invalid window size. Must be between {config.MIN_WINDOW_SIZE} and {config.MAX_WINDOW_SIZE}\n")
                    except ValueError:
                        print("❌ Window size must be an integer\n")
                
                elif param == "persona":
                    if value in config.PERSONAS:
                        self.persona = value
                        print(f"✓ Persona set to '{value}'\n")
                    else:
                        print(f"❌ Unknown persona. Available: {', '.join(config.PERSONAS.keys())}\n")
                
                else:
                    print(f"❌ Unknown parameter: {param}\n")
            else:
                print("❌ Usage: /set <parameter> <value>\n")
        
        elif cmd == "info":
            self.show_info()
            
        else:
            print(f"❌ Unknown command: /{cmd}. Type '/help' for available commands.\n")
    
    def show_help(self):
        """Display help message."""
        help_text = """
Available Commands:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  /help                   Show this help message
  /exit or /quit          Exit the chatbot
  /history                Display current conversation window
  /clear                  Clear conversation history
  /save [filename]        Save conversation to file
  /set window <N>         Change memory window size (1-10)
  /set persona <name>     Change persona (concise/formal/creative/default)
  /info                   Show current settings and model info
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        print(help_text)
    
    def show_info(self):
        """Display current configuration and model info."""
        model_info = self.model_loader.get_model_info()
        
        info_text = f"""
Current Configuration:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Model:           {model_info['model_name']}
  Device:          {model_info['device']}
  Persona:         {self.persona}
  Window Size:     {self.memory.window_size} exchanges
  Turns in Memory: {len(self.memory)}
  Total Turns:     {len(self.memory.get_full_history())}
  Seed:            {model_info['seed']}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        print(info_text)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Conversational Chatbot with HuggingFace Models",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default=config.DEFAULT_MODEL,
        help=f"HuggingFace model name (default: {config.DEFAULT_MODEL})"
    )
    
    parser.add_argument(
        "--window",
        type=int,
        default=config.DEFAULT_WINDOW_SIZE,
        help=f"Conversation window size (default: {config.DEFAULT_WINDOW_SIZE})"
    )
    
    parser.add_argument(
        "--persona",
        type=str,
        default="default",
        choices=list(config.PERSONAS.keys()),
        help="Initial persona preset"
    )
    
    args = parser.parse_args()
    
    # Validate window size
    if not validate_window_size(args.window):
        print(f"❌ Window size must be between {config.MIN_WINDOW_SIZE} and {config.MAX_WINDOW_SIZE}")
        sys.exit(1)
    
    # Create and start interface
    interface = ChatInterface(
        model_name=args.model,
        window_size=args.window,
        persona=args.persona
    )
    
    interface.start()


if __name__ == "__main__":
    main()