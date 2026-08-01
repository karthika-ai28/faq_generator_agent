"""FAQ Generator Agent — a LangChain agent that anticipates the questions real customers would ask and then writes clear, 
friendly FAQ answers.

Setup: pip install -r requirements.txt, copy .env.example to .env, add your key.
Run:   python faq_generator_agent.py
"""

import logging
import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# ----------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("faq_generator")

load_dotenv()
if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY").startswith("sk-your"):
    logger.error("OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
    sys.exit(1)

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.7)

# ----------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------

CUSTOMER_QUESTIONS = PromptTemplate(
    input_variables=["service_description"],
    template="""You are a professional customer questions anticipator.
Given the following service_description, Predict the 8-10 most likely customer questions - covering pricing, 
usage, compatibility, returns/support, and common doubts.

service_description: {service_description}

Write the realistic customer questions with:
- grouped by theme
- Well-organized questions

Return ONLY the customer questions, nothing else.""",
)

FAQ_ANSWERS = PromptTemplate(
    input_variables=["drafted_questions"],
    template="""You are an expert at FAQ Answers.

Take this FAQ drafted_questions and rewrite it to sound like the questions real customers would ask and then writes clear, 
friendly FAQ answers and produce complete FAQ section ready to publish on a website.

Rules:
- Customer support friendly tone
- Use simple, clear language
- Avoid jargon
- Provide concise answers

FAQ drafted_questions:
{drafted_questions}

Return ONLY the FAQ answers, nothing else.""",
)


@tool
def anticipate_customer_questions(service_description: str) -> str:
    """Create a customer questions list from a brief service_description. Use this FIRST."""
    logger.info("[anticipate_customer_questions] drafting questions: %s", service_description)
    result = llm.invoke(CUSTOMER_QUESTIONS.format(service_description=service_description))
    content = result.content
    # llm.invoke may return a string or a list; ensure we always return a string
    if isinstance(content, list):
        try:
            return "\n".join(str(c) for c in content)
        except Exception:
            return str(content)
    return str(content)


@tool
def write_faq_answers(drafted_questions: str) -> str:
    """Rewrite a formal drafted_questions to create friendly FAQ answers. Use AFTER anticipate_customer_questions."""
    logger.info("[write_faq_answers] humanizing drafted_questions")
    result = llm.invoke(FAQ_ANSWERS.format(drafted_questions=drafted_questions))
    content = result.content
    if isinstance(content, list):
        try:
            return "\n".join(str(c) for c in content)
        except Exception:
            return str(content)
    return str(content)


# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------

SYSTEM_PROMPT = """You are a FAQ Generator assistant. Your job is to help users create clear, helpful, and customer-focused FAQs from a product, service, or business description.

When the user gives you a service description, follow these steps:

1. First, use the `anticipate_customer_questions` tool to identify the most likely questions that real customers would ask about the service.
2. Then, use the `write_faq_answers` tool to generate clear, accurate, and friendly answers for each anticipated question.
3. Return a complete FAQ section ready to publish on a website.

Always use both tools in order: first `anticipate_customer_questions`, then `write_faq_answers`."""

agent = create_agent(model=llm, tools=[anticipate_customer_questions, write_faq_answers], system_prompt=SYSTEM_PROMPT)


def run_faq_generator(faq_service_description: str) -> str:
    """Run the agent on a FAQ service_description and return the generated FAQ."""
    result = agent.invoke({"messages": [HumanMessage(content=faq_service_description)]})
    return result["messages"][-1].content


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def main() -> None:
    print("\nFAQ Generator Agent (LangChain + OpenAI)")
    print("Describe the FAQ you want to generate. Type 'quit' to exit.\n")

    while True:
        faq_service_description = input("Your FAQ service_description: ").strip()
        if not faq_service_description:
            continue
        if faq_service_description.lower() in ("quit", "exit", "q"):
            break

        try:
            faq = run_faq_generator(faq_service_description)
            print("\n" + "=" * 60)
            print(faq)
            print("=" * 60 + "\n")
        except Exception as e:
            logger.error("Agent failed: %s", e)


if __name__ == "__main__":
    main()
