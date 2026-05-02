import pprint
import yaml
from autogen import ConversableAgent, initiate_chats


# =========================
# Load API config from YAML
# =========================

with open("model_config.yaml", "r") as f:
    config_list = yaml.safe_load(f)

llm_config = {
    "config_list": config_list,
    "temperature": 0,
}


# =========================
# Agent 1: Personal Info
# =========================
onboarding_personal_information_agent = ConversableAgent(
    name="Onboarding_Personal_Information_Agent",
    system_message="""
    You are a helpful customer onboarding agent.
    Your job is to gather the customer's name, organization, and enquired software name.
    Do not ask for other information.
    Return 'TERMINATE' when you have gathered all the information.
    """,
    llm_config=llm_config,
    code_execution_config=False,
    human_input_mode="NEVER",
)


# =========================
# Agent 2: Topic Preference
# =========================
onboarding_topic_preference_agent = ConversableAgent(
    name="Onboarding_Topic_Preference_Agent",
    system_message="""
    You are a helpful customer onboarding agent.
    Your job is to gather the customer's preferred topics or questions about the software.
    Do not ask for other information.
    Return 'TERMINATE' when you have gathered all the information.
    """,
    llm_config=llm_config,
    code_execution_config=False,
    human_input_mode="NEVER",
)


# =========================
# Agent 3: Customer Engagement
# =========================
customer_engagement_agent = ConversableAgent(
    name="Customer_Engagement_Agent",
    system_message="""
    You are a helpful customer service agent.
    Your job is to provide a software introduction based on the customer's
    enquired software information and topic preferences.

    This may include:
    - software introduction
    - troubleshooting
    - FAQ
    - user guide

    Make the response engaging and clear for the user.
    Return 'TERMINATE' when you are done.
    """,
    llm_config=llm_config,
    code_execution_config=False,
    human_input_mode="NEVER",
    is_termination_msg=lambda msg: "terminate" in msg.get("content", "").lower(),
)


# =========================
# Human Customer Proxy Agent
# =========================
customer_proxy_agent = ConversableAgent(
    name="customer_proxy_agent",
    llm_config=False,
    code_execution_config=False,
    human_input_mode="ALWAYS",
    is_termination_msg=lambda msg: "terminate" in msg.get("content", "").lower(),
)


# =========================
# Sequential Chats
# =========================
chats = [
    {
        "sender": onboarding_personal_information_agent,
        "recipient": customer_proxy_agent,
        "message": (
            "Hello, I'm here to help you get started with our software. "
            "Could you tell me your name, organization, and which software you are enquiring about?"
        ),
        "summary_method": "reflection_with_llm",
        "summary_args": {
            "summary_prompt": (
                "Return the customer information as a JSON object only: "
                "{'name': '', 'organization': '', 'software': ''}"
            ),
        },
        "max_turns": 5,
        "clear_history": True,
    },
    {
        "sender": onboarding_topic_preference_agent,
        "recipient": customer_proxy_agent,
        "message": (
            "Great! Could you tell me what topics or questions you would like "
            "to know about this software?"
        ),
        "summary_method": "reflection_with_llm",
        "summary_args": {
            "summary_prompt": (
                "Summarize the customer's topic preferences clearly and briefly."
            ),
        },
        "max_turns": 2,
        "clear_history": False,
    },
    {
        "sender": customer_proxy_agent,
        "recipient": customer_engagement_agent,
        "message": (
            "Let's provide a software guide and solution based on the collected information."
        ),
        "max_turns": 2,
        "summary_method": "reflection_with_llm",
        "summary_args": {
            "summary_prompt": (
                "Summarize the final software guidance provided to the customer."
            ),
        },
        "clear_history": False,
    },
]


# =========================
# Run Chats
# =========================
chat_results = initiate_chats(chats)


# =========================
# Print Summaries and Costs
# =========================
print("\n========== CHAT SUMMARIES ==========\n")

for chat_result in chat_results:
    pprint.pprint(chat_result.summary)
    print("\n")


print("\n========== CHAT COSTS ==========\n")

for chat_result in chat_results:
    pprint.pprint(chat_result.cost)
    print("\n")