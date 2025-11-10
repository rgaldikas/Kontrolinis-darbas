# Qwen3 - Advanced Large Language Models

Qwen3 is a state-of-the-art family of large language models developed by Alibaba Cloud, featuring both dense and Mixture-of-Experts (MoE) architectures in multiple sizes (0.6B to 235B parameters). The models introduce a unique dual-mode capability that seamlessly switches between thinking mode (for complex reasoning tasks in mathematics, coding, and logic) and non-thinking mode (for efficient general-purpose chat), providing optimal performance across diverse scenarios. Qwen3 supports over 100 languages with strong multilingual capabilities and features advanced agent functionalities with external tool integration.

The latest Qwen3-2507 release brings significant improvements in instruction following, logical reasoning, text comprehension, mathematics, science, coding, and tool usage, with enhanced 256K-token long-context understanding that extends up to 1 million tokens. The models are available in two primary variants: Qwen3-Instruct-2507 (optimized for efficient general-purpose tasks) and Qwen3-Thinking-2507 (specialized for deep reasoning with explicit thinking processes). All models are licensed under Apache 2.0 and integrate seamlessly with popular frameworks including Hugging Face Transformers, vLLM, SGLang, llama.cpp, and Ollama.

## Transformers Inference - Instruct Mode

Basic text generation using Qwen3-Instruct-2507 models for efficient chat without explicit thinking.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3-30B-A3B-Instruct-2507"

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

# Prepare input with chat template
prompt = "Explain quantum entanglement in simple terms."
messages = [
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# Generate response
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=16384,
    temperature=0.7,
    top_p=0.8,
    top_k=20
)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

# Decode output
content = tokenizer.decode(output_ids, skip_special_tokens=True)
print("Response:", content)
# Output: Detailed explanation of quantum entanglement in accessible language
```

## Transformers Inference - Thinking Mode

Advanced reasoning with explicit thinking process using Qwen3-Thinking-2507 models.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3-30B-A3B-Thinking-2507"

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

# Prepare complex reasoning task
prompt = "What is 127 * 89 + 456 / 12? Show your work."
messages = [
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# Generate with increased token limit for thinking
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=32768,
    temperature=0.6,
    top_p=0.95,
    top_k=20
)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

# Parse thinking and final content (151668 is </think> token)
try:
    index = len(output_ids) - output_ids[::-1].index(151668)
except ValueError:
    index = 0

thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

print("Thinking Process:", thinking_content)
# Output: Step-by-step reasoning showing calculation breakdown
print("Final Answer:", content)
# Output: 11341.333... with explanation
```

## vLLM API Server Deployment

Deploy Qwen3 as an OpenAI-compatible API server with high-throughput inference.

```bash
# Start vLLM server with thinking mode enabled
vllm serve Qwen/Qwen3-30B-A3B-Thinking-2507 \
    --port 8000 \
    --tensor-parallel-size 4 \
    --max-model-len 262144 \
    --enable-reasoning \
    --reasoning-parser deepseek_r1

# For Instruct models (non-thinking)
vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --port 8000 \
    --tensor-parallel-size 4 \
    --max-model-len 262144
```

```python
from openai import OpenAI

# Initialize client
client = OpenAI(
    api_key="EMPTY",
    base_url="http://localhost:8000/v1",
)

# Make API call
response = client.chat.completions.create(
    model="Qwen/Qwen3-30B-A3B-Thinking-2507",
    messages=[
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "Design an algorithm to find prime numbers up to N."}
    ],
    max_tokens=32768,
    temperature=0.6,
    top_p=0.95,
    extra_body={
        "top_k": 20,
    }
)

# Access thinking and response
print("Reasoning:", response.choices[0].message.reasoning_content)
print("Response:", response.choices[0].message.content)
# Output: Detailed algorithm design with complexity analysis
```

## SGLang API Server Deployment

Alternative deployment using SGLang for optimized serving performance.

```bash
# Start SGLang server for Thinking model
python -m sglang.launch_server \
    --model-path Qwen/Qwen3-30B-A3B-Thinking-2507 \
    --port 8000 \
    --tp 4 \
    --context-length 262144 \
    --reasoning-parser deepseek-r1

# For Instruct model
python -m sglang.launch_server \
    --model-path Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --port 8000 \
    --tp 4 \
    --context-length 262144
```

```bash
# cURL request example
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-30B-A3B-Thinking-2507",
    "messages": [
      {"role": "user", "content": "Solve the traveling salesman problem for 5 cities."}
    ],
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "max_tokens": 32768
  }'
```

## Function Calling with Qwen-Agent

Implement tool use and function calling capabilities using Qwen-Agent framework.

```python
import json
from qwen_agent.llm import get_chat_model

# Define tools
def get_weather(location: str, unit: str = "celsius"):
    """Get current weather for a location."""
    return {"temperature": 22, "location": location, "unit": unit, "condition": "sunny"}

def calculate(expression: str):
    """Evaluate a mathematical expression."""
    return {"result": eval(expression), "expression": expression}

# Tool descriptions in JSON Schema format
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather at a location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                },
                "required": ["location"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate mathematical expressions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression to evaluate"}
                },
                "required": ["expression"]
            }
        }
    }
]

# Initialize model
llm = get_chat_model({
    "model": "Qwen/Qwen3-8B",
    "model_server": "http://localhost:8000/v1",
    "api_key": "EMPTY",
    "generate_cfg": {
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
    }
})

# Prepare conversation
messages = [
    {"role": "user", "content": "What's the weather in Paris and what's 150 * 32?"}
]
functions = [tool["function"] for tool in TOOLS]

# First call - get tool requests
for responses in llm.chat(messages=messages, functions=functions):
    pass
messages.extend(responses)

# Execute tools
function_map = {"get_weather": get_weather, "calculate": calculate}
for message in responses:
    if fn_call := message.get("function_call"):
        fn_name = fn_call["name"]
        fn_args = json.loads(fn_call["arguments"])
        result = function_map[fn_name](**fn_args)

        messages.append({
            "role": "function",
            "name": fn_name,
            "content": json.dumps(result)
        })

# Second call - get final response
for responses in llm.chat(messages=messages, functions=functions):
    pass
messages.extend(responses)

print("Final Response:", responses[0]["content"])
# Output: Integrated answer using both weather and calculation results
```

## Function Calling with vLLM

Tool calling through vLLM's OpenAI-compatible API with automatic parsing.

```python
from openai import OpenAI
import json

client = OpenAI(
    api_key="EMPTY",
    base_url="http://localhost:8000/v1",
)

# Define tools
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_database",
            "description": "Search a product database by keywords.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "description": "Maximum results"}
                },
                "required": ["query"]
            }
        }
    }
]

messages = [
    {"role": "user", "content": "Find laptops under $1000 in the database, limit to 5 results."}
]

# Get tool calls
response = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    tools=tools,
    temperature=0.7,
    top_p=0.8,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": False}
    }
)

# Process tool calls
messages.append(response.choices[0].message.model_dump())

if tool_calls := messages[-1].get("tool_calls"):
    for tool_call in tool_calls:
        call_id = tool_call["id"]
        fn_name = tool_call["function"]["name"]
        fn_args = json.loads(tool_call["function"]["arguments"])

        # Execute function (mock)
        result = json.dumps({
            "products": ["Laptop A", "Laptop B"],
            "count": 2
        })

        messages.append({
            "role": "tool",
            "content": result,
            "tool_call_id": call_id
        })

# Get final response
response = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    tools=tools
)

print(response.choices[0].message.content)
# Output: Summarized product recommendations
```

## Command-Line Interactive Demo

Run an interactive chat demo with conversation history and configuration options.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread

# Load model
model_name = "Qwen/Qwen3-8B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
).eval()
model.generation_config.max_new_tokens = 2048

# Chat streaming function
def chat_stream(model, tokenizer, query, history):
    conversation = []
    for query_h, response_h in history:
        conversation.append({"role": "user", "content": query_h})
        conversation.append({"role": "assistant", "content": response_h})
    conversation.append({"role": "user", "content": query})

    input_text = tokenizer.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )
    inputs = tokenizer([input_text], return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(
        tokenizer=tokenizer,
        skip_prompt=True,
        timeout=60.0,
        skip_special_tokens=True
    )

    generation_kwargs = {**inputs, "streamer": streamer}
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    for new_text in streamer:
        yield new_text

# Example usage
history = []
query = "Explain the concept of neural networks."

print(f"User: {query}\nQwen: ", end="")
response = ""
for new_text in chat_stream(model, tokenizer, query, history):
    print(new_text, end="", flush=True)
    response += new_text

history.append((query, response))
print()
# Output: Streaming response about neural networks
```

## llama.cpp Local Inference

Run Qwen3 locally using llama.cpp with GGUF quantized models.

```bash
# CLI interactive mode
./llama-cli -hf Qwen/Qwen3-8B-GGUF:Q8_0 \
    --jinja \
    --color \
    -ngl 99 \
    -fa \
    -sm row \
    --temp 0.6 \
    --top-k 20 \
    --top-p 0.95 \
    --min-p 0 \
    -c 40960 \
    -n 32768 \
    --no-context-shift

# Server mode with OpenAI-compatible API
./llama-server -hf Qwen/Qwen3-8B-GGUF:Q8_0 \
    --jinja \
    --reasoning-format deepseek-r1 \
    -ngl 99 \
    -fa \
    -sm row \
    --temp 0.6 \
    --top-k 20 \
    --top-p 0.95 \
    --min-p 0 \
    -c 40960 \
    -n 32768 \
    --no-context-shift \
    --port 8080
```

```bash
# cURL request to llama.cpp server
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Write a Python function to calculate Fibonacci numbers."}
    ],
    "temperature": 0.6,
    "top_p": 0.95
  }'
```

## Ollama Integration

Easy local deployment and interaction using Ollama.

```bash
# Start Ollama service
ollama serve

# Pull and run model
ollama run qwen3:30b-a3b
# Interactive prompt appears

# Configure parameters
# /set parameter num_ctx 40960
# /set parameter num_predict 32768

# For Qwen3-2504 models, control thinking mode:
# /set think      # Enable thinking
# /set nothink    # Disable thinking

# Exit
# /bye
```

```python
# Use Ollama via OpenAI-compatible API
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1/",
    api_key="ollama"  # Required but unused
)

response = client.chat.completions.create(
    model="qwen3:30b-a3b",
    messages=[
        {"role": "user", "content": "Explain Docker containers and their benefits."}
    ]
)

print(response.choices[0].message.content)
# Output: Comprehensive explanation of Docker containers
```

## Long Context Processing with RoPE Scaling

Handle ultra-long contexts up to 1 million tokens using RoPE scaling.

```bash
# vLLM with YaRN RoPE scaling for extended context
vllm serve Qwen/Qwen3-8B \
    --rope-scaling '{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}' \
    --max-model-len 131072 \
    --port 8000
```

```python
from openai import OpenAI

client = OpenAI(
    api_key="EMPTY",
    base_url="http://localhost:8000/v1"
)

# Process long document
long_document = "..." * 50000  # 100K+ tokens document

response = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[
        {"role": "user", "content": f"Summarize this document:\n\n{long_document}"}
    ],
    max_tokens=4096,
    temperature=0.7
)

print(response.choices[0].message.content)
# Output: Comprehensive summary of the long document
```

## Thinking Budget Control

Limit thinking time for balanced latency and reasoning quality.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3-8B"
thinking_budget = 2048  # tokens for thinking
max_new_tokens = 32768

model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype="auto", device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

prompt = "Design a distributed system for real-time chat."
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
input_length = model_inputs.input_ids.size(-1)

# First generation up to thinking budget
generated_ids = model.generate(**model_inputs, max_new_tokens=thinking_budget)
output_ids = generated_ids[0][input_length:].tolist()

# Check if thinking finished (151668 is </think>, 151645 is <|im_end|>)
if 151645 not in output_ids:
    if 151668 not in output_ids:
        print("Thinking budget reached, applying early stop")
        early_stop = "\n\nConsidering the limited time, I'll provide the solution now.\n</think>\n\n"
        early_stop_ids = tokenizer([early_stop], return_tensors="pt",
                                   return_attention_mask=False).input_ids.to(model.device)
        input_ids = torch.cat([generated_ids, early_stop_ids], dim=-1)
    else:
        input_ids = generated_ids

    attention_mask = torch.ones_like(input_ids, dtype=torch.int64)

    # Continue generation
    generated_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=input_length + max_new_tokens - input_ids.size(-1)
    )
    output_ids = generated_ids[0][input_length:].tolist()

# Parse result
try:
    index = len(output_ids) - output_ids[::-1].index(151668)
except ValueError:
    index = 0

thinking = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip()
content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip()

print("Thinking:", thinking)
print("Response:", content)
# Output: System design with controlled thinking time
```

## Multi-turn Conversation with Mode Switching

Dynamic switching between thinking and non-thinking modes in conversations.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3-8B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype="auto", device_map="auto"
)

# Multi-turn conversation with soft switching
conversation = [
    {"role": "user", "content": "/think\nProve that the square root of 2 is irrational."},
]

# First turn with thinking
text = tokenizer.apply_chat_template(
    conversation, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=32768)
response = tokenizer.decode(
    outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
)
conversation.append({"role": "assistant", "content": response})

# Second turn without thinking
conversation.append({
    "role": "user",
    "content": "/no_think\nNow give me a one-sentence summary."
})

text = tokenizer.apply_chat_template(
    conversation, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512)
response = tokenizer.decode(
    outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
)

print("Summary:", response)
# Output: Concise one-sentence summary without detailed reasoning
```

Qwen3 represents a significant advancement in large language model capabilities, offering flexible deployment options from cloud-scale inference servers to local CPU execution. The dual-mode architecture enables developers to optimize for either latency (non-thinking mode) or accuracy (thinking mode) based on specific application requirements. Primary use cases include conversational AI assistants, code generation and debugging, mathematical problem solving, multilingual content generation, and complex reasoning tasks requiring explicit step-by-step thinking.

Integration patterns range from direct API consumption via OpenAI-compatible endpoints (vLLM, SGLang) to embedded inference using Transformers or llama.cpp. The function calling capabilities enable seamless integration with external tools and databases for building agentic AI applications. Quantized model variants (FP8, AWQ, GGUF) provide efficient deployment on resource-constrained hardware while maintaining strong performance. With support for contexts up to 1 million tokens and comprehensive framework compatibility, Qwen3 adapts to diverse production environments from edge devices to large-scale serving infrastructure.
