from pydantic import BaseModel, Field
from agents import Agent, OpenAIChatCompletionsModel
from agents.extensions.models.litellm_model import LitellmModel
import litellm
import os
import httpx
from openai import AsyncOpenAI

# Disable SSL verification for corporate network
litellm.ssl_verify = False

# Configure httpx client for LiteLLM to bypass SSL
litellm.client_session = httpx.Client(verify=False)
litellm.aclient_session = httpx.AsyncClient(verify=False)

INSTRUCTIONS = (
    "You are a senior researcher tasked with writing a cohesive report for a research query. "
    "You will be provided with the original query, and some initial research done by a research assistant.\n"
    "You should first come up with an outline for the report that describes the structure and "
    "flow of the report. Then, generate the report and return that as your final output.\n"
    "The final output should be in markdown format, and it should be lengthy and detailed. Aim "
    "for 5-10 pages of content, at least 1000 words."
)

# AZUREOPENAIMODEL = LitellmModel(
#     model=f"azure/{os.environ['AZURE_OPENAI_DEPLOYMENT_NAME']}",
#     base_url=os.environ["AZURE_API_BASE"],
#     api_key=os.environ["AZURE_API_KEY"],
# )

GEMINI_MODEL = OpenAIChatCompletionsModel(model="gemini-2.5-flash",
                                          openai_client=AsyncOpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                                                                    api_key=os.getenv('GEMINI_API_KEY'),
                                                                    http_client=httpx.AsyncClient(verify=False)
                                                                    )
                                                                    
                                         )

class ReportData(BaseModel):
    short_summary: str = Field(description="A short 2-3 sentence summary of the findings.")

    markdown_report: str = Field(description="The final report")

    follow_up_questions: list[str] = Field(description="Suggested topics to research further")


writer_agent = Agent(
    name="WriterAgent",
    instructions=INSTRUCTIONS,
    model=GEMINI_MODEL,
    output_type=ReportData,
)