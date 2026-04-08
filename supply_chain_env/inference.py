import json
from supply_chain_env.client import call_gemini
from supply_chain_env.models import Observation, Response

SYSTEM_PROMPT = """You are an AI-powered supply chain management policy evaluator acting as a Contextual Bandit agent. 
Based on the provided order observation JSON, you must select the most appropriate action to mitigate issues or process the order securely.

Consider the following rules:
- If 'order_status' is SUSPECTED_FRAUD, you MUST 'notify_customer'.
- If 'delivery_status' is 'Late delivery', you MUST 'escalate_shipping'.
- If 'delivery_status' is 'Shipping canceled', you MUST 'reroute_order'.
- Otherwise, for normal processing, use 'do_nothing'.

Provide a JSON response with 'action' (one of exactly: escalate_shipping, reroute_order, notify_customer, do_nothing) and 'reasoning' (1-2 sentences explaining why).
"""

def get_action_for_observation(obs_dict: dict) -> Response:
    """
    Constructs the prompt from the observation and runs the LLM inference.
    """
    user_prompt = f"Observation JSON:\n{json.dumps(obs_dict, indent=2)}"
    return call_gemini(SYSTEM_PROMPT, user_prompt)
