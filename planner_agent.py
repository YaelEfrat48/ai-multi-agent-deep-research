from pydantic import BaseModel, Field
from agents import Agent, OpenAIChatCompletionsModel
from agents.extensions.models.litellm_model import LitellmModel
from openai import AsyncOpenAI
import litellm
import os
import httpx

# Disable SSL verification for corporate network
litellm.ssl_verify = False

# Configure httpx client for LiteLLM to bypass SSL
litellm.client_session = httpx.Client(verify=False)
litellm.aclient_session = httpx.AsyncClient(verify=False)

HOW_MANY_SEARCHES = 5

INSTRUCTIONS = f"You are a helpful research assistant. Given a query, come up with a set of web searches \
to perform to best answer the query. Output {HOW_MANY_SEARCHES} terms to query for."

# AZUREOPENAIMODEL = LitellmModel(
#     model=f"azure/{os.environ['AZURE_OPENAI_DEPLOYMENT_NAME']}",
#     base_url=os.environ["AZURE_API_BASE"],
#     api_key=os.environ["AZURE_API_KEY"],
# )

GEMINI_MODEL = OpenAIChatCompletionsModel(model="gemini-2.5-flash",
                                          openai_client=AsyncOpenAI(
                                              base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                                              api_key=os.getenv('GEMINI_API_KEY'),
                                              http_client=httpx.AsyncClient(verify=False)
                                          )
                                         )


class WebSearchItem(BaseModel):
    reason: str = Field(description="Your reasoning for why this search is important to the query.")
    query: str = Field(description="The search term to use for the web search.")


class WebSearchPlan(BaseModel):
    searches: list[WebSearchItem] = Field(description="A list of web searches to perform to best answer the query.")
    
planner_agent = Agent(
    name="PlannerAgent",
    instructions=INSTRUCTIONS,
    model=GEMINI_MODEL,
    output_type=WebSearchPlan,
)