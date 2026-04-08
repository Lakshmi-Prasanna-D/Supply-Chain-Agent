from supply_chain_env.models import Observation

def get_correct_action(obs: Observation) -> str:
    """
    Evaluates the ground truth correct action based on strict deterministic rules.
    """
    is_fraud = obs.order_status == "SUSPECTED_FRAUD"
    is_late = obs.delivery_status == "Late delivery"
    is_canceled = obs.delivery_status == "Shipping canceled"

    if is_fraud:
        return "notify_customer"
    if is_late:
        return "escalate_shipping"
    if is_canceled:
        return "reroute_order"
    
    return "do_nothing"

def compute_reward(correct_action: str, taken_action: str, obs: Observation) -> float:
    """
    Computes purely numeric scalar reward based on the rules grid.
    Returns +10.0 for correctness, +5.0 for partial correctness, -5.0 for incorrect, -10.0 for failing/invalid.
    """
    VALID_ACTIONS = {"escalate_shipping", "reroute_order", "notify_customer", "do_nothing"}

    if taken_action not in VALID_ACTIONS:
        return -10.0

    if correct_action == "notify_customer": # Fraud Case
        if taken_action == "notify_customer": return 10.0
        elif taken_action == "do_nothing": return -10.0
        else: return -5.0
        
    elif correct_action == "escalate_shipping": # Late Case
        if taken_action == "escalate_shipping": return 10.0
        elif taken_action == "notify_customer": return 5.0
        elif taken_action == "do_nothing": return -10.0
        else: return -5.0

    elif correct_action == "reroute_order": # Canceled Case
        if taken_action == "reroute_order": return 10.0
        elif taken_action == "notify_customer": return 5.0
        elif taken_action == "do_nothing": return -10.0
        else: return -5.0

    else: # Normal / Do nothing required
        if taken_action == "do_nothing": return 10.0
        else: return -5.0
