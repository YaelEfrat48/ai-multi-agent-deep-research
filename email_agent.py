import os
from typing import Dict

import sendgrid
from sendgrid.helpers.mail import Email, Mail, Content, To
from agents import Agent, function_tool, OpenAIChatCompletionsModel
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

@function_tool
def send_email(subject: str, html_body: str) -> Dict[str, str]:
    """Send an email with the given subject and HTML body"""
    sg = sendgrid.SendGridAPIClient(api_key=os.environ.get("SENDGRID_API_KEY"))
    from_email = Email("yaelef48@gmail.com")  # put your verified sender here
    to_email = To("yaelef48@gmail.com")  # put your recipient here
    content = Content("text/html", html_body)
    mail = Mail(from_email, to_email, subject, content).get()
    response = sg.client.mail.send.post(request_body=mail)
    print("Email response", response.status_code)
    return "success"


INSTRUCTIONS = """You are able to send a nicely formatted HTML email based on a detailed report.
You will be provided with a detailed report. You should use your tool to send one email, providing the 
report converted into clean, well presented HTML with an appropriate subject line."""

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

email_agent = Agent(
    name="Email agent",
    instructions=INSTRUCTIONS,
    tools=[send_email],
    model=GEMINI_MODEL,
)
