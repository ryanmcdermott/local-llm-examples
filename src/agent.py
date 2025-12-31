from llama_cpp import Llama
import requests
from datetime import datetime
import json
import re


llm = Llama(
    model_path="./Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    n_ctx=8192,        # context window
    n_threads=8,       # CPU threads
    n_batch=512,       # batching for speed,
    verbose=False,
)

# ============================================================================
# TOOLS
# ============================================================================

def get_weather(city: str, state: str) -> dict:
    """Get current weather for a city and state using Open-Meteo API."""
    geocode_url = "https://geocoding-api.open-meteo.com/v1/search"
    geocode_params = {
        "name": f"{city}",
        "count": 5,
        "language": "en",
        "format": "json"
    }

    geo_response = requests.get(geocode_url, params=geocode_params)
    geo_response.raise_for_status()
    geo_data = geo_response.json()

    if "results" not in geo_data:
        return {"error": f"Location not found: {city}, {state}"}

    location = None
    state_lower = state.lower()
    for result in geo_data["results"]:
        admin1 = result.get("admin1", "").lower()
        if state_lower in admin1 or admin1 in state_lower:
            location = result
            break

    if not location:
        for result in geo_data["results"]:
            if result.get("country_code") == "US":
                location = result
                break

    if not location:
        location = geo_data["results"][0]

    lat, lon = location["latitude"], location["longitude"]

    weather_url = "https://api.open-meteo.com/v1/forecast"
    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph"
    }

    weather_response = requests.get(weather_url, params=weather_params)
    weather_response.raise_for_status()
    weather_data = weather_response.json()

    current = weather_data["current"]

    weather_codes = {
        0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Foggy", 48: "Depositing rime fog",
        51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
        61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
        71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
        80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
        95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail"
    }

    return {
        "location": f"{location['name']}, {location.get('admin1', '')}",
        "temperature_f": current["temperature_2m"],
        "humidity_percent": current["relative_humidity_2m"],
        "wind_speed_mph": current["wind_speed_10m"],
        "conditions": weather_codes.get(current["weather_code"], "Unknown")
    }



def get_time() -> str:
    """Get the current date and time."""
    now = datetime.now()
    return now.strftime("%B %d, %Y %I:%M %p")


def calculator(expression: str) -> dict:
    """
    Evaluate a mathematical expression safely.
    Supports: +, -, *, /, **, %, sqrt, abs, round
    Examples: "2 + 2", "sqrt(16)", "15 * 0.20", "round(3.14159, 2)"
    """
    try:
        # Clean and validate the expression
        expr = expression.strip()

        # Define allowed operations
        allowed_names = {
            "sqrt": lambda x: x ** 0.5,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "pow": pow,
        }

        # Only allow safe characters and functions
        safe_pattern = r'^[\d\s\+\-\*\/\.\(\)\,\%\^a-z]+$'
        if not re.match(safe_pattern, expr.lower()):
            return {"error": f"Invalid characters in expression: {expr}"}

        # Replace ^ with ** for exponentiation
        expr = expr.replace('^', '**')

        # Evaluate safely
        result = eval(expr, {"__builtins__": {}}, allowed_names)

        return {
            "expression": expression,
            "result": result
        }
    except Exception as e:
        return {"error": f"Could not evaluate '{expression}': {str(e)}"}


def convert_units(value: float, from_unit: str, to_unit: str) -> dict:
    """
    Convert between common units.

    Supported conversions:
    - Length: miles/km, feet/meters, inches/cm
    - Weight: pounds/kg, ounces/grams
    - Temperature: fahrenheit/celsius
    """
    # Coerce value to float (LLMs sometimes pass strings)
    value = float(value)

    conversions = {
        # Length
        ("miles", "km"): lambda x: x * 1.60934,
        ("km", "miles"): lambda x: x / 1.60934,
        ("feet", "meters"): lambda x: x * 0.3048,
        ("meters", "feet"): lambda x: x / 0.3048,
        ("inches", "cm"): lambda x: x * 2.54,
        ("cm", "inches"): lambda x: x / 2.54,
        # Weight
        ("pounds", "kg"): lambda x: x * 0.453592,
        ("kg", "pounds"): lambda x: x / 0.453592,
        ("ounces", "grams"): lambda x: x * 28.3495,
        ("grams", "ounces"): lambda x: x / 28.3495,
        # Temperature
        ("fahrenheit", "celsius"): lambda x: (x - 32) * 5/9,
        ("celsius", "fahrenheit"): lambda x: (x * 9/5) + 32,
    }

    from_unit = from_unit.lower().strip()
    to_unit = to_unit.lower().strip()

    key = (from_unit, to_unit)
    if key not in conversions:
        available = ", ".join([f"{f}->{t}" for f, t in conversions.keys()])
        return {"error": f"Conversion from {from_unit} to {to_unit} not supported. Available: {available}"}

    result = conversions[key](value)
    return {
        "original": f"{value} {from_unit}",
        "converted": f"{result:.4f} {to_unit}",
        "value": round(result, 4)
    }


def web_search(query: str) -> dict:
    """
    Simulate a web search (returns mock results for demo purposes).
    In production, this would connect to a real search API.
    """
    # This is a mock implementation for demonstration
    return {
        "query": query,
        "note": "This is a simulated search result for demonstration",
        "results": [
            f"Result 1 for '{query}': Relevant information found",
            f"Result 2 for '{query}': Additional context available",
        ]
    }


# ============================================================================
# TOOL REGISTRY
# ============================================================================

TOOLS = {
    "get_weather": get_weather,
    "get_time": get_time,
    "calculator": calculator,
    "convert_units": convert_units,
    "web_search": web_search,
}

TOOL_DEFINITIONS = """[
    {
        "name": "get_weather",
        "description": "Get current weather for a city and state in the US.",
        "parameters": {"city": "string", "state": "string"}
    },
    {
        "name": "get_time",
        "description": "Get the current date and time. No parameters needed.",
        "parameters": {}
    },
    {
        "name": "calculator",
        "description": "Evaluate math expressions. Supports +, -, *, /, **, sqrt(), round(), etc.",
        "parameters": {"expression": "string (e.g., '15 * 0.20' or 'sqrt(144)')"}
    },
    {
        "name": "convert_units",
        "description": "Convert between units (miles/km, pounds/kg, fahrenheit/celsius, etc.)",
        "parameters": {"value": "number", "from_unit": "string", "to_unit": "string"}
    },
    {
        "name": "web_search",
        "description": "Search the web for information on a topic.",
        "parameters": {"query": "string"}
    },
    {
        "name": "final_answer",
        "description": "Use this when you have ALL the information needed to fully answer the user's question. Provide your complete response.",
        "parameters": {"answer": "string - your complete response to the user"}
    }
]"""


# ============================================================================
# AGENTIC LOOP
# ============================================================================

def agent(user_query: str, max_iterations: int = 10, verbose: bool = True) -> str:
    """
    Run an agentic loop that can call multiple tools to answer a question.

    The agent will:
    1. Analyze the user's question
    2. Decide which tool(s) to call
    3. Execute tools and observe results
    4. Continue until it has enough information
    5. Provide a final answer

    Args:
        user_query: The user's question or task
        max_iterations: Maximum number of tool calls (safety limit)
        verbose: Whether to print intermediate steps

    Returns:
        The final answer string
    """

    system_prompt = f"""You are an AI assistant that solves problems step by step using tools.

AVAILABLE TOOLS:
{TOOL_DEFINITIONS}

INSTRUCTIONS:
1. Think about what information you need to answer the user's question
2. Call tools one at a time to gather information
3. After each tool result, decide if you need more information
4. When you have ALL needed information, use the "final_answer" tool

RESPONSE FORMAT - You must respond with ONLY a JSON object:
{{"name": "tool_name", "arguments": {{"param1": "value1"}}}}

EXAMPLES:
- Calculator: {{"name": "calculator", "arguments": {{"expression": "100 * 0.15"}}}}
- Weather: {{"name": "get_weather", "arguments": {{"city": "Seattle", "state": "Washington"}}}}
- Convert: {{"name": "convert_units", "arguments": {{"value": 100, "from_unit": "fahrenheit", "to_unit": "celsius"}}}}
- Final: {{"name": "final_answer", "arguments": {{"answer": "Your complete response here"}}}}

Remember: Respond with ONLY the JSON object, no other text."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query}
    ]

    if verbose:
        print(f"\n{'='*60}")
        print(f"USER: {user_query}")
        print('='*60)

    for iteration in range(max_iterations):
        if verbose:
            print(f"\n--- Iteration {iteration + 1} ---")

        # Get LLM response
        response = llm.create_chat_completion(
            messages=messages,
            max_tokens=500,
            temperature=0.1,
        )

        llm_response = response["choices"][0]["message"]["content"].strip()

        if verbose:
            print(f"LLM Response: {llm_response}")

        # Parse the tool call
        try:
            # Try to parse the entire response as JSON first
            tool_call = None
            try:
                tool_call = json.loads(llm_response)
            except json.JSONDecodeError:
                # Try to find JSON by matching balanced braces
                start = llm_response.find('{')
                if start != -1:
                    depth = 0
                    for i, char in enumerate(llm_response[start:], start):
                        if char == '{':
                            depth += 1
                        elif char == '}':
                            depth -= 1
                            if depth == 0:
                                tool_call = json.loads(llm_response[start:i+1])
                                break

            if tool_call is None:
                raise json.JSONDecodeError("No JSON found", llm_response, 0)

            tool_name = tool_call["name"]
            tool_args = tool_call.get("arguments", {})
        except (json.JSONDecodeError, KeyError) as e:
            if verbose:
                print(f"Parse error: {e}")
            # Ask the model to try again
            messages.append({"role": "assistant", "content": llm_response})
            messages.append({"role": "user", "content": "Please respond with ONLY a valid JSON object for a tool call."})
            continue

        # Check for final answer
        if tool_name == "final_answer":
            final_response = tool_args.get("answer", llm_response)
            if verbose:
                print(f"\n{'='*60}")
                print(f"FINAL ANSWER: {final_response}")
                print('='*60)
            return final_response

        # Execute the tool
        if tool_name not in TOOLS:
            error_msg = f"Unknown tool: {tool_name}"
            if verbose:
                print(f"Error: {error_msg}")
            messages.append({"role": "assistant", "content": llm_response})
            messages.append({"role": "user", "content": f"Error: {error_msg}. Please use a valid tool."})
            continue

        try:
            result = TOOLS[tool_name](**tool_args)
            result_str = json.dumps(result, indent=2) if isinstance(result, dict) else str(result)
            if verbose:
                print(f"Tool [{tool_name}] Result: {result_str}")
        except Exception as e:
            result_str = f"Error executing {tool_name}: {str(e)}"
            if verbose:
                print(result_str)

        # Add to conversation history
        messages.append({"role": "assistant", "content": llm_response})
        messages.append({"role": "user", "content": f"Tool result from {tool_name}:\n{result_str}\n\nContinue with the next tool call or use final_answer if you have all needed information."})

    return "Max iterations reached. Could not complete the task."


# ============================================================================
# EXAMPLES
# ============================================================================

def run_examples():
    """Run example queries that demonstrate agentic behavior."""

    examples = [
        # Weather + unit conversion
        "What's the weather in Miami, Florida? Convert the temperature to Celsius.",
        
        # Multi-step calculation
        "What is a 20% tip on a $85.50 restaurant bill? Also convert that tip amount to euros (assume 1 dollar = 0.92 euros, use the calculator).",

        # Simple calculation
        "What is the square root of 144 plus 25% of 80?",
    ]

    print("\n" + "="*70)
    print("AGENTIC BEHAVIOR DEMONSTRATION")
    print("="*70)
    print("\nThis demo shows how the agent uses multiple tools in sequence")
    print("to solve complex, multi-step problems.\n")

    # Run the first example to show agentic behavior
    example = examples[0]
    print(f"Example Query: {example}\n")
    result = agent(example, verbose=True)


if __name__ == "__main__":
    run_examples()
