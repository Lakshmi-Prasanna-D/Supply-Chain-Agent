import time
from supply_chain_env.env import MinimalEnv
from supply_chain_env.inference import get_action_for_observation

def run_simulation(env: MinimalEnv, num_episodes: int = 100) -> dict:
    start_time = time.time()
    
    total_reward = 0.0
    correct_actions_count = 0
    action_counts = {
        "escalate_shipping": 0,
        "reroute_order": 0,
        "notify_customer": 0,
        "do_nothing": 0
    }
    action_log = []

    for _ in range(num_episodes):
        obs = env.reset()
        
        # Inference Step
        infer_start = time.time()
        response = get_action_for_observation(obs)
        infer_time = time.time() - infer_start
        
        # Environment Step
        _, reward, _, info = env.step(response.action, response.reasoning)
        
        # Aggregation
        total_reward += reward
        is_correct = info.get("correct_action") == response.action
        if is_correct:
            correct_actions_count += 1
            
        action_counts[response.action] = action_counts.get(response.action, 0) + 1
        
        action_log.append({
            "episode_id": info.get("episode_id"),
            "observation": obs,
            "inferred_action": response.action,
            "correct_action": info.get("correct_action"),
            "reasoning": response.reasoning,
            "reward": reward,
            "latency_sec": round(infer_time, 3)
        })
        
        # Free-tier rate limit protection
        time.sleep(1.5)

    end_time = time.time()
    
    return {
        "metrics": {
            "num_episodes": num_episodes,
            "success_rate": round(correct_actions_count / num_episodes * 100, 2) if num_episodes else 0.0,
            "average_reward": round(total_reward / num_episodes, 2) if num_episodes else 0.0,
            "total_reward": total_reward,
            "action_distribution": action_counts,
            "total_time_sec": round(end_time - start_time, 2)
        },
        "log": action_log
    }
