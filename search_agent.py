from agents import Agent, WebSearchTool, ModelSettings, function_tool , OpenAIChatCompletionsModel
from agents.extensions.models.litellm_model import LitellmModel
import litellm
import os
import requests
import httpx
from openai import AsyncOpenAI

# Disable SSL verification for corporate network
litellm.ssl_verify = False

# Configure httpx client for LiteLLM to bypass SSL
litellm.client_session = httpx.Client(verify=False)
litellm.aclient_session = httpx.AsyncClient(verify=False)

INSTRUCTIONS = (
    "You are a research assistant. Given a search term, you search the web for that term and "
    "produce a concise summary of the results. The summary must 2-3 paragraphs and less than 300 "
    "words. Capture the main points. Write succintly, no need to have complete sentences or good "
    "grammar. This will be consumed by someone synthesizing a report, so its vital you capture the "
    "essence and ignore any fluff. Do not include any additional commentary other than the summary itself."
)

# AZUREOPENAIMODEL = LitellmModel(
#     model=f"azure/{os.environ['AZURE_OPENAI_DEPLOYMENT_NAME']}",
#     base_url=os.environ["AZURE_API_BASE"],
#     api_key=os.environ["AZURE_API_KEY"],
# )

GEMINI_MODEL = OpenAIChatCompletionsModel(model="gemini-2.5-pro",
                                          openai_client=AsyncOpenAI(
                                              base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                                              api_key=os.getenv('GEMINI_API_KEY'),
                                              http_client=httpx.AsyncClient(verify=False)
                                          )
                                         )

@function_tool
def ddg_lite(query: str) -> str:
    """Keyless DuckDuckGo LITE search page."""
    resp = requests.get(
        "https://lite.duckduckgo.com/lite/",
        params={"q": query},
        verify=False,
        timeout=10
    )
    resp.raise_for_status()
    return resp.text

search_agent = Agent(
    name="Search agent",
    instructions=INSTRUCTIONS,
    tools=[ddg_lite],
    model=GEMINI_MODEL,
    model_settings=ModelSettings(tool_choice="required"),
)