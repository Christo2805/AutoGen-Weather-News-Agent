
import asyncio
import os

from dotenv import load_dotenv
from ddgs import DDGS

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient


# Load environment variables
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENAI_API_KEY is missing. Please check your .env file."
    )


# Step 1: Create DuckDuckGo weather news search tool
def search_weather_news(city: str) -> str:
    """
    Search the internet for today's weather news,
    weather conditions, forecasts, and alerts for the given city.
    Return the latest relevant news search results.
    """

    try:
        results = DDGS().news(
            query=f"{city} weather today",
            max_results=5
        )

        if not results:
            return f"No weather news found for {city}."

        return str(results)

    except Exception as e:
        return f"Weather search failed: {str(e)}"


# Step 2: Get city from user
city = input("Which city? ").strip()

if not city:
    raise ValueError("Please enter a valid city name.")


# Step 3: Create OpenAI model client
model_client = OpenAIChatCompletionClient(
    model="gpt-4o-mini",
    api_key=API_KEY
)


# Step 4: Create AutoGen Weather News Agent
agent = AssistantAgent(
    name="weather_news",
    model_client=model_client,

    tools=[search_weather_news],

    system_message="""
    You are a Weather News Assistant.

    Your responsibilities:
    1. Search for today's weather news using the provided tool.
    2. Summarize the latest weather information.
    3. Mention important weather alerts if available.
    4. Use simple English.
    5. Give exactly THREE short lines.
    6. Do not provide unnecessary explanations.
    7. Do not invent weather information.
    """,

    reflect_on_tool_use=True
)


# Step 5: Run the agent
async def main():

    try:
        print("\nStarting Weather News Agent...\n")

        await Console(
            agent.run_stream(
                task=f"Find today's weather news for {city}."
            )
        )

    finally:
        # Close the OpenAI model client
        await model_client.close()


# Step 6: Execute program
if __name__ == "__main__":
    asyncio.run(main())
