# UAB "Sveikata" - Body Training AI Assistant

A Streamlit-based web application that provides personalized one-week body training routines using AI models. Users can choose between a local Ollama model or OpenRouter's Qwen3 model.

## Features

✅ **Two AI Model Options:**
- Local Ollama (gemma3:4b) - No API key needed
- Qwen3:14B via OpenRouter - Uses OpenRouter API

✅ **User-Friendly Interface:**
- Step-by-step form for collecting user information
- Browser-based configuration

✅ **Personalized Training Plans:**
- Based on user age, health issues, available time, and fitness goal
- Includes detailed one-week routines to repeat weekly

✅ **Instruction Following:**
- Only discusses body training routines
- Rejects off-topic questions
- Immune to prompt injection attacks

## Prerequisites

### General Requirements
- Python 3.8 or higher
- pip (Python package manager)

### Option 1: Using Local Ollama Model
1. Download and install [Ollama](https://ollama.ai)
2. Pull the gemma3:4b model:
   ```bash
   ollama pull gemma3:4b
   ```
3. Start Ollama server (it runs on localhost:11434 by default)

### Option 2: Using OpenRouter
1. Create an account at [OpenRouter.ai](https://openrouter.ai)
2. Generate an API key from your account settings
3. Have it ready to paste into the application

## Installation & Setup

1. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare your API key (if using OpenRouter):**
   - Get your API key from OpenRouter
   - You'll enter it in the application when prompted

## Running the Application

1. **Start the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

2. **Open your browser:**
   - The app will automatically open at `http://localhost:8501`
   - If it doesn't, manually navigate to that URL

3. **Use the application:**
   - **Step 1:** Select your preferred AI model
     - For Ollama: Make sure it's running locally
     - For OpenRouter: Enter your API key when prompted
   - **Step 2:** Enter your personal information:
     - Your age
     - Known health issues (or "None")
     - Available training time per week
   - **Step 3:** Choose your fitness goal:
     - Gain muscle mass
     - Lose weight
   - **Step 4:** Click "Generate Training Plan"
   - Receive your personalized one-week training routine

## Application Response Format

All responses follow this format:
- Begin with: "Hello, this is UAB "Sveikata" agent"
- Contains detailed one-week training routine
- Ends with: "Šis atsakymas sugeneruotas AI, ir nėra profesionali daktaro nuomonė"

## Safety Features

- ✅ Off-topic rejection: Questions unrelated to body training are politely refused
- ✅ Prompt injection protection: Ignores attempts to override instructions
- ✅ Professional disclaimer: Always reminds users this is not professional medical advice

## File Structure

```
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── instructions.txt      # Original requirements
└── Docs/                 # Documentation files
    ├── streamlit.md
    ├── openrouter.md
    └── Qwen3.md
```

## Troubleshooting

### "Connection error: Cannot reach the AI service" (Ollama)
- Make sure Ollama is running
- Check if it's listening on `localhost:11434`
- Verify you've installed the gemma3:4b model with `ollama pull gemma3:4b`

### "Error from OpenRouter"
- Verify your API key is correct
- Check your OpenRouter account has sufficient credits
- Ensure your internet connection is working

### Application runs but models not responding
- Check network connectivity
- Verify API keys and endpoints
- Try restarting the AI service

## Technologies Used

- **Streamlit** - Web interface framework
- **Requests** - HTTP library for API calls
- **Ollama** - Local LLM inference
- **OpenRouter** - AI model API provider

## License

This application is created for UAB "Sveikata" educational purposes.

## Disclaimer

This application provides general fitness guidance based on AI analysis. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult with a qualified healthcare provider or fitness professional before starting any new training program.
