# local-llm-examples

Simple examples of how to run a local LLM from Python. Examples include:

* Chat
* Tool calling
* Agent

# Installation

1. Install OS Pre-requisites:
```
sudo apt update
sudo apt install -y \
  build-essential \
  cmake \
  ninja-build \
  python3-dev
```

2. Obtain an account from Hugging Face, if you don't already have: 
https://huggingface.co/

3. Download the Hugging Face CLI from: 
https://huggingface.co/docs/huggingface_hub/en/guides/cli

4. Download an LLM model, the default is Llama 3.2 3B:

```
hf download bartowski/Llama-3.2-3B-Instruct-GGUF --include "Llama-3.2-3B-Instruct-Q4_K_M.gguf" --local-dir ./
```

5. Run `uv sync`

# Running

## Chat example

`uv run src/chat.py`

## Tool call example

`uv run src/tool_calling.py`

## Agent example

`uv run src/agent.py`