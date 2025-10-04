# 🤖 Conversational Chatbot with HuggingFace

A production-ready CLI chatbot with sliding-window memory management, persona switching, and modular architecture. Built with HuggingFace transformers and optimized for both CPU and GPU environments.

## ✨ Features

- **Advanced Memory Management**: Sliding window conversation context with configurable size (1-10 exchanges)
- **Multiple Personas**: Dynamic switching between concise, formal, creative, and default modes
- **Interactive CLI**: Rich command interface with conversation history, save functionality, and runtime configuration
- **Modern Model Integration**: Support for Google Gemma, GPT-2, DialoGPT, and other HuggingFace models
- **Smart Prompt Engineering**: Uses model-specific chat templates for optimal response generation
- **Modular Architecture**: Clean separation of concerns with extensible design
- **Robust Error Handling**: Graceful degradation and comprehensive logging
- **Conversation Persistence**: Save and load conversation history

## 📋 Prerequisites

- **Python**: 3.8 or higher
- **RAM**: 2GB minimum (4GB+ recommended for larger models)
- **GPU**: Optional but recommended for better performance
- **Storage**: 500MB-2GB depending on model choice
- **OS**: Windows, Linux, or macOS

## 🚀 Installation

### 1. Clone the repository
```bash
git clone https://github.com/prudvireddyNS/Conversational-Chatbot-with-HuggingFace.git
cd Conversational-Chatbot-with-HuggingFace
```

### 2. Create virtual environment
```bash
python -m venv venv

# Linux/Mac
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify installation
```bash
python interface.py --help
```

## 🎯 Usage

### Basic Usage
```bash
python interface.py
```

### With Custom Settings
```bash
python interface.py --model google/gemma-2b-it --window 5 --persona creative
```

### Command-Line Arguments
- `--model`: HuggingFace model name (default: `google/gemma-2b-it`)
- `--window`: Memory window size, 1-10 (default: `3`)
- `--persona`: Initial persona: `concise`, `formal`, `creative`, `default`

## 💬 Sample Interaction

```
==============================================================
🤖 Conversational Chatbot - HuggingFace CLI
==============================================================
Model: google/gemma-2b-it
Memory Window: 3 exchanges
Persona: default

Type '/help' for available commands
==============================================================

User: What is machine learning?
Bot: Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It uses algorithms to find patterns in data and make predictions or decisions.

User: Can you give me an example?
Bot: A classic example is email spam filtering. The system learns from thousands of emails labeled as spam or not spam, then predicts whether new incoming emails are spam based on patterns it discovered in the training data.

User: /history

============================================================
Current Memory Window (size: 3)
============================================================
[2025-01-15 10:23:45] User: What is machine learning?
[2025-01-15 10:23:47] Bot: Machine learning is a subset...
[2025-01-15 10:24:12] User: Can you give me an example?
[2025-01-15 10:24:15] Bot: A classic example is email spam...
============================================================

User: /set persona creative
✓ Persona set to 'creative'

User: Tell me a story about AI helping humanity.
Bot: In a world facing climate crisis, an AI named ARIA analyzed countless data streams to discover a breakthrough in carbon capture technology. Working alongside human scientists, ARIA helped design revolutionary systems that began healing our planet, proving that artificial intelligence could be humanity's greatest ally in creating a sustainable future.

User: /save demo_session.txt
✓ Conversation saved to demo_session.txt

User: /exit

👋 Exiting chatbot. Goodbye!
```

## 🎮 Available Commands

| Command | Description |
|---------|-------------|
| `/help` | Show help message |
| `/exit` or `/quit` | Exit the chatbot |
| `/history` | Display current conversation window |
| `/clear` | Clear conversation history |
| `/save [filename]` | Save conversation to file |
| `/set window <N>` | Change memory window size (1-10) |
| `/set persona <name>` | Switch persona (concise/formal/creative/default) |
| `/info` | Show current settings and model info |

## 🏗️ Project Structure

```
chatbot-cli/
├── config.py              # Configuration settings, personas, and model parameters
├── model_loader.py        # HuggingFace model loading and text generation pipeline
├── chat_memory.py         # Sliding-window memory management with summarization
├── interface.py           # Interactive CLI interface and command handling
├── utils.py               # Prompt building, logging, token estimation, file I/O
├── requirements.txt       # Python dependencies (PyTorch, Transformers, etc.)
├── .gitignore            # Git ignore rules for Python projects
├── README.md             # Comprehensive documentation
├── cli/                  # Virtual environment directory
│   ├── Scripts/          # Windows activation scripts
│   ├── Lib/              # Installed packages
│   └── pyvenv.cfg        # Environment configuration
└── __pycache__/          # Python bytecode cache
```

## 🎭 Personas Explained

**Concise**: Brief, to-the-point responses (max 50 tokens)
- Use case: Quick Q&A, factual lookups
- Example: "Machine learning is a subset of AI that enables systems to learn from data."

**Formal**: Professional, detailed responses (max 100 tokens)
- Use case: Business communications, technical explanations
- Example: "Machine learning represents a sophisticated branch of artificial intelligence that enables computational systems to identify patterns within datasets and subsequently make predictions or decisions based on those identified patterns."

**Creative**: Imaginative, expressive responses (max 150 tokens)
- Use case: Brainstorming, storytelling, creative writing
- Example: "Picture machine learning as a digital oracle, tirelessly sifting through mountains of data to uncover hidden treasures of insight that transform how we understand our world."

**Default**: Balanced, accurate responses (max 100 tokens)
- Use case: General conversation, educational purposes
- Example: "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It uses algorithms to find patterns in data and make predictions."

## 🔧 Design Decisions & Technical Implementation

### 1. Advanced Memory Management
**Choice**: Sliding window with configurable size (1-10 exchanges)
- ✅ **Pros**: Predictable memory usage, maintains conversation coherence
- ✅ **Implementation**: Deque-based history with automatic overflow handling
- ⚠️ **Tradeoff**: Loses context beyond window size
- **Future**: Optional summarization for older context

### 2. Model Integration Strategy
**Default**: `google/gemma-2b-it` (2B parameters)
- ✅ **Pros**: Superior conversation quality, better instruction following
- ✅ **Performance**: Optimized for both CPU and GPU inference
- **Alternative Models**: 
  - `gpt2`: Classic transformer model
  - `distilgpt2`: Lightweight version (82M parameters)
  - `microsoft/DialoGPT-small`: Conversation-optimized
  - `TinyLlama/TinyLlama-1.1B-Chat-v1.0`: Efficient small model

### 3. Smart Prompt Engineering
**Approach**: Model-specific chat templates with system prompts
- ✅ **Implementation**: Uses tokenizer's `apply_chat_template()` for optimal formatting
- ✅ **Persona Integration**: System prompts seamlessly integrated into conversation flow
- ✅ **Robustness**: Handles conversation windows that don't start with user turns
- **Template Support**: Specifically optimized for Gemma models

### 4. Token Management & Optimization
**Strategy**: Hybrid approach with character estimation and tokenizer validation
- ✅ **Estimation**: Fast character-based token counting (1 token ≈ 4 chars)
- ✅ **Validation**: Uses actual tokenizer for prompt building
- ✅ **Efficiency**: Conservative limits prevent memory overflow
- **Context Limits**: MAX_CONTEXT_TOKENS = 512 for reliable performance

### 5. Error Handling & Robustness
**Implementation**: Comprehensive exception handling throughout
- ✅ **Model Loading**: Graceful fallback and clear error messages
- ✅ **Generation**: Safe handling of generation failures
- ✅ **Memory Management**: Protected against invalid window sizes
- ✅ **File I/O**: Safe conversation saving with encoding handling

## 📖 API Documentation

### Core Classes

#### `ChatInterface`
Main CLI interface class that orchestrates the conversation flow.

```python
from interface import ChatInterface

# Initialize with custom settings
interface = ChatInterface(
    model_name="google/gemma-2b-it",
    window_size=5,
    persona="creative"
)

# Start the interactive session
interface.start()
```

#### `ModelLoader`
Handles HuggingFace model loading and text generation.

```python
from model_loader import ModelLoader

# Initialize model loader
loader = ModelLoader(model_name="gpt2")

# Load the model
if loader.load_model():
    # Generate text
    response = loader.generate("Hello, how are you?")
    print(response)
```

#### `ChatMemory`
Manages conversation history with sliding window mechanism.

```python
from chat_memory import ChatMemory

# Initialize memory with window size
memory = ChatMemory(window_size=3)

# Add conversation turns
memory.add_turn("user", "What is Python?")
memory.add_turn("bot", "Python is a high-level programming language.")

# Get current context
context = memory.get_context()
```

### Configuration Options

All configuration options are available in `config.py`:

- **Model Settings**: Default models, generation parameters
- **Memory Settings**: Window size limits, token limits
- **Persona Presets**: System prompts and token limits for each persona
- **CLI Settings**: Prompt prefixes, command prefixes
- **Generation Settings**: Temperature, top_p, top_k, max tokens

## 🚀 Advanced Usage Examples

### Custom Model Integration
```python
# Use a different HuggingFace model
python interface.py --model microsoft/DialoGPT-medium --window 7
```

### Batch Processing
```python
# Save multiple conversations
python interface.py --model gpt2 --persona formal
# Use /save command multiple times during session
```

### Performance Optimization
```python
# For CPU-only systems
python interface.py --model distilgpt2 --window 3

# For GPU systems
python interface.py --model google/gemma-2b-it --window 5
```

## 🔧 Troubleshooting

### Common Issues

**Model Loading Failures**
```bash
# Ensure stable internet connection for model download
# Clear HuggingFace cache if needed
transformers-cli cache-dir
```

**Memory Issues**
```bash
# Reduce window size for lower memory usage
python interface.py --window 2 --model distilgpt2

# Use smaller model for CPU-only systems
python interface.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

**CUDA/GPU Issues**
```bash
# Force CPU mode by setting environment variable
export CUDA_VISIBLE_DEVICES=""
python interface.py --model gpt2
```

**Slow Performance**
- Use smaller models (`distilgpt2`, `TinyLlama`)
- Reduce window size
- Ensure PyTorch is properly installed with CUDA support

## 🤝 Contributing

### Development Setup
```bash
git clone <your-fork>
cd chatbot-cli
python -m venv dev_env
source dev_env/bin/activate  # Linux/Mac
# or
dev_env\Scripts\activate  # Windows
pip install -r requirements.txt
```

### Code Style
- Follow PEP 8 guidelines
- Use type hints where applicable
- Add docstrings to new functions and classes
- Test changes with multiple models and personas

### Adding New Features
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- HuggingFace for providing excellent transformer models and libraries
- Google for the Gemma model series
- The open-source community for continuous improvements and feedback

## 📞 Support

For questions, issues, or contributions:
- Open an issue on GitHub
- Check existing documentation and examples
- Review the troubleshooting section above

---

**Happy Chatting!** 🤖✨

