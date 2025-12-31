
from llama_cpp import Llama


llm = Llama(
    model_path="./Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    n_ctx=8192,        # context window
    n_threads=8,       # CPU threads
    n_batch=512,       # batching for speed,
    verbose=False,
)

def chat():
    """Run a continuous chat loop with conversation history."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant."}
    ]

    print("Chat started. Type 'quit' or 'exit' to end the conversation.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        # Add user message to history
        messages.append({"role": "user", "content": user_input})

        # Send full conversation history to LLM with streaming
        print("\nAssistant: ", end="", flush=True)

        stream = llm.create_chat_completion(
            messages=messages,
            max_tokens=200,
            temperature=0.7,
            stream=True,
        )

        # Collect streamed response
        assistant_message = ""
        for chunk in stream:
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                token = delta["content"]
                assistant_message += token
                print(token, end="", flush=True)

        print("\n")

        # Add assistant response to history
        messages.append({"role": "assistant", "content": assistant_message})

chat()