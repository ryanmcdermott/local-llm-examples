from llama_cpp import Llama
import requests
from datetime import datetime
import json


llm = Llama(
    model_path="./Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    n_ctx=8192,        # context window
    n_threads=8,       # CPU threads
    n_batch=512,       # batching for speed,
    verbose=False,
)

"""
Tools.
"""
def get_weather(city: str, state: str) -> dict:
    """
    Get current weather for a city and state using Open-Meteo API.
    
    Args:
        city: City name (e.g., "San Francisco")
        state: State name or abbreviation (e.g., "California" or "CA")
    
    Returns:
        Dictionary with weather information
    """
    # First, geocode the location using Open-Meteo's geocoding API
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
        raise ValueError(f"Location not found: {city}, {state}")
    
    # Find the result matching the state (check admin1 field)
    location = None
    state_lower = state.lower()
    for result in geo_data["results"]:
        admin1 = result.get("admin1", "").lower()
        if state_lower in admin1 or admin1 in state_lower:
            location = result
            break
    
    # Fall back to first US result if no state match
    if not location:
        for result in geo_data["results"]:
            if result.get("country_code") == "US":
                location = result
                break
    
    if not location:
        location = geo_data["results"][0]
    
    lat, lon = location["latitude"], location["longitude"]
    
    # Get weather data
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
    
    # Weather code descriptions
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

def tell_me_a_joke() -> dict:
    """
    Fetch a random joke from the Official Joke API.
    
    Returns:
        Dictionary containing joke details (type, setup, punchline, id)
    """
    url = "https://official-joke-api.appspot.com/random_joke"
    
    response = requests.get(url)
    response.raise_for_status()
    
    return response.json()

def get_time():
    # Get current date and time formatted
    now = datetime.now()
    formatted = now.strftime("%B %d, %Y %-I:%M%p").lower()
    # Fix the AM/PM to be lowercase and adjust formatting
    formatted = now.strftime("%B %d, %Y %-I:%M") + now.strftime("%p").lower()

    return formatted


def input_output():
    output = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "When did humans land on the moon? Give only the date, and be precise."}
        ],
        max_tokens=200,
        temperature=0.7,
    )

    print('\n\n\n')

    print(output["choices"][0]["message"]["content"])

"""
LLM example.
"""
def tool_calling():
    function_definitions = """[
    {
        "name": "get_weather",
        "description": "Get current weather information for a specific city and state in the US.",
        "example": '{{"name": "get_weather", "arguments": {{"city": "Seattle", "state": "Washington"}}}}',
        "parameters": {
            "type": "dict",
            "required": ["city", "state"],
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The name of the city (e.g., 'San Francisco', 'New York')"
                },
                "state": {
                    "type": "string",
                    "description": "The state name or abbreviation (e.g., 'California', 'CA', 'New York', 'NY')"
                }
            }
        }
    },
    {
        "name": "get_time",
        "description": "Get the current date and time. No parameters required.",
        "example": '{{"name": "get_time", "arguments": {{}}}}',
        "parameters": {
            "type": "dict",
            "required": [],
            "properties": {}
        }
    },
    {
        "name": "tell_me_a_joke",
        "description": "Fetch a random joke. No parameters required. Use this when the user asks for a joke or wants to hear something funny.",
        "example": '{{"name": "tell_me_a_joke", "arguments": {{}}}}'
        "parameters": {
            "type": "dict",
            "required": [],
            "properties": {}
        }
    }
]"""

    system_prompt = """You are a function calling assistant. Given a user question, determine which function to call.

Respond with ONLY a JSON object in this format:
{{"name": "function_name", "arguments": {{"param1": "value1"}}}}

IMPORTANT: The "arguments" field should contain ONLY the actual parameter values to pass to the function.

See the "example" string in each function for how to call it.

Do NOT copy the parameter schema. Just provide the actual values or an empty object {{}}.

Available functions:\n{functions}\n""".format(functions=function_definitions)

    # User query - change this to test different tools
    # user_query = "What's the weather like in Seattle, Washington?"
    user_query = "What time is it right now? Just tell the time and nothing else"
    # user_query = "Tell me a joke!"

    print(f"User: {user_query}\n")

    # Step 1: Ask LLM to decide which function to call
    response = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query}
        ],
        max_tokens=200,
        temperature=0.1,
    )

    llm_response = response["choices"][0]["message"]["content"].strip()

    # Step 2: Parse the JSON function call from LLM response
    try:
        function_call = json.loads(llm_response)
        func_name = function_call["name"]
        params = function_call.get("arguments", {})
    except (json.JSONDecodeError, KeyError) as e:
        print(f"Failed to parse function call: {llm_response}")
        return

    # Step 3: Execute the function
    available_functions = {
        "get_weather": get_weather,
        "get_time": get_time,
        "tell_me_a_joke": tell_me_a_joke,
    }

    if func_name not in available_functions:
        print(f"Unknown function: {func_name}")
        return

    try:
        result = available_functions[func_name](**params)
        # print(f"Function result: {result}\n")
    except Exception as e:
        print(f"Error executing function: {e}")
        return

    # Step 4: Send result back to LLM for interpretation
    if isinstance(result, dict):
        result_str = json.dumps(result, indent=2)
    else:
        result_str = str(result)

    interpretation_prompt = f"""The user asked: "{user_query}"

You called the function {func_name} and received this result:
{result_str}

Please provide a natural, friendly response to the user based on this information. Be concise but informative."""

    print("Assistant: ", end="", flush=True)

    stream = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": "You are a helpful assistant. Interpret the data provided and respond naturally to the user's question."},
            {"role": "user", "content": interpretation_prompt}
        ],
        max_tokens=300,
        temperature=0.7,
        stream=True,
    )

    for chunk in stream:
        delta = chunk["choices"][0]["delta"]
        if "content" in delta:
            print(delta["content"], end="", flush=True)

    print()


tool_calling()