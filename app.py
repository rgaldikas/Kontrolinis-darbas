import streamlit as st
import requests
import json
import os

# Set page configuration
st.set_page_config(page_title="UAB Sveikata - Body Training AI", layout="centered")

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .header {
        text-align: center;
        color: #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1 class='header'>🏋️ UAB 'Sveikata' Body Training AI Assistant</h1>", unsafe_allow_html=True)
st.markdown("---")

# Initialize session state
if "model_selected" not in st.session_state:
    st.session_state.model_selected = None
if "api_key" not in st.session_state:
    st.session_state.api_key = None
if "user_age" not in st.session_state:
    st.session_state.user_age = None
if "health_issues" not in st.session_state:
    st.session_state.health_issues = None
if "training_time" not in st.session_state:
    st.session_state.training_time = None
if "goal" not in st.session_state:
    st.session_state.goal = None

# Step 1: Model Selection
st.subheader("Step 1: Choose Your AI Model")
model_choice = st.radio(
    "Which model would you like to use?",
    ["Local Ollama (gemma3:4b)", "Qwen3:14B via OpenRouter"],
    horizontal=False
)

if model_choice:
    st.session_state.model_selected = model_choice
    
    # If OpenRouter selected, ask for API key
    if model_choice == "Qwen3:14B via OpenRouter":
        api_key_input = st.text_input(
            "Enter your OpenRouter API Key:",
            type="password",
            help="Your API key is required to use the Qwen3 model."
        )
        if api_key_input:
            st.session_state.api_key = api_key_input
            st.success("API key saved!")
    else:
        st.info("Using local Ollama model. Make sure Ollama is running on localhost:11434")

# Step 2: User Data Collection
if st.session_state.model_selected:
    st.markdown("---")
    st.subheader("Step 2: Enter Your Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input(
            "Your Age:",
            min_value=1,
            max_value=120,
            value=st.session_state.user_age,
            step=1
        )
        st.session_state.user_age = age
    
    with col2:
        training_time = st.selectbox(
            "Time you can dedicate per week:",
            ["Select...", "30 minutes", "1 hour", "2 hours", "3 hours", "5+ hours"],
            index=0
        )
        if training_time != "Select...":
            st.session_state.training_time = training_time
    
    health_issues = st.text_area(
        "Known health issues (if none, write 'None'):",
        value=st.session_state.health_issues or "",
        height=100
    )
    st.session_state.health_issues = health_issues
    
    # Step 3: Goal Selection
    st.markdown("---")
    st.subheader("Step 3: Choose Your Goal")
    
    goal = st.radio(
        "What is your primary goal?",
        ["Gain muscle mass", "Lose weight"],
        horizontal=False
    )
    st.session_state.goal = goal

# Step 4: Generate Response
if st.session_state.model_selected and st.session_state.user_age and st.session_state.training_time and st.session_state.health_issues and st.session_state.goal:
    st.markdown("---")
    
    if st.button("Generate Training Plan", type="primary", use_container_width=True):
        with st.spinner("Generating your personalized training plan..."):
            # Prepare the prompt
            prompt = f"""You are an expert fitness coach. Based on the following user information, provide a detailed one-week body training routine.

User Information:
- Age: {st.session_state.user_age} years old
- Health Issues: {st.session_state.health_issues}
- Available Training Time: {st.session_state.training_time}
- Goal: {st.session_state.goal}

Important instructions:
1. Provide a specific one-week training routine that the user should repeat every week
2. Make sure the routine is appropriate for their age and health conditions
3. Adjust intensity based on available time
4. Include warm-up and cool-down exercises
5. Only discuss body training routines

Start your response with: "Hello, this is UAB "Sveikata" agent"
End your response with: "Šis atsakymas sugeneruotas AI, ir nėra profesionali daktaro nuomonė"

Please provide the training plan:"""

            response_text = ""
            
            try:
                if st.session_state.model_selected == "Local Ollama (gemma3:4b)":
                    # Call Ollama API
                    response = requests.post(
                        "http://localhost:11434/api/generate",
                        json={
                            "model": "gemma3:4b",
                            "prompt": prompt,
                            "stream": False
                        },
                        timeout=120
                    )
                    
                    if response.status_code == 200:
                        response_text = response.json()["response"]
                    else:
                        st.error(f"Error from Ollama: {response.status_code}")
                        st.error("Make sure Ollama is running on localhost:11434 with gemma3:4b model installed.")
                
                else:  # OpenRouter
                    if not st.session_state.api_key:
                        st.error("Please provide your OpenRouter API key first.")
                    else:
                        response = requests.post(
                            "https://openrouter.ai/api/v1/chat/completions",
                            headers={
                                "Authorization": f"Bearer {st.session_state.api_key}",
                                "Content-Type": "application/json"
                            },
                            json={
                                "model": "qwen/qwen3-14b",
                                "messages": [
                                    {"role": "user", "content": prompt}
                                ]
                            },
                            timeout=120
                        )
                        
                        if response.status_code == 200:
                            response_text = response.json()["choices"][0]["message"]["content"]
                        else:
                            error_data = response.json()
                            st.error(f"Error from OpenRouter: {response.status_code}")
                            st.error(f"Details: {error_data.get('error', {}).get('message', 'Unknown error')}")
                
                if response_text:
                    st.markdown("---")
                    st.subheader("Your Personalized Training Plan")
                    st.markdown(response_text)
                    
                    # Add download button
                    st.download_button(
                        label="Download Training Plan",
                        data=response_text,
                        file_name="training_plan.txt",
                        mime="text/plain"
                    )
            
            except requests.exceptions.ConnectionError:
                st.error("❌ Connection error: Cannot reach the AI service.")
                if st.session_state.model_selected == "Local Ollama (gemma3:4b)":
                    st.error("Please make sure Ollama is running on localhost:11434")
                else:
                    st.error("Please check your internet connection and API key.")
            except requests.exceptions.Timeout:
                st.error("⏱️ Request timeout: The AI service took too long to respond. Please try again.")
            except Exception as e:
                st.error(f"❌ An error occurred: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: gray; font-size: 12px;'>
        <p>UAB "Sveikata" - Your Digital Health and Fitness Partner</p>
        <p>Powered by AI | Never replace professional medical advice</p>
    </div>
""", unsafe_allow_html=True)
