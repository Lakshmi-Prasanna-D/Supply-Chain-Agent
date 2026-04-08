import pandas as pd
import random
import os
import uuid
import logging
from supply_chain_env.models import Observation
from supply_chain_env.rules import get_correct_action, compute_reward
from openenv.core.env_server.interfaces import Environment

logger = logging.getLogger("supply_chain_env")
logger.setLevel(logging.INFO)

class MinimalEnv(Environment):
    def __init__(self, data_path: str = None):
        self.data_path = data_path or os.environ.get("DATA_PATH", "data/DataCoSupplyChainDataset.csv")
        try:
            self.df = pd.read_csv(self.data_path)
            logger.info(f"Loaded dataset from {self.data_path} with {len(self.df)} records.")
        except Exception as e:
            logger.error(f"Failed to load dataset from {self.data_path}: {e}")
            self.df = pd.DataFrame()
            
        self.current_obs: Observation = None
        self.episode_id: str = None

    def reset(self, task_type: str = None) -> dict:
        """
        Samples a random row from the dataset and initializes the contextual bandit episode.
        """
        if self.df.empty:
            raise ValueError("Dataset is empty or failed to load.")
            
        row = self.df.sample(1).iloc[0]
        self.episode_id = str(uuid.uuid4())
        
        self.current_obs = Observation(
            order_id=str(row["Order Id"]),
            delivery_status=str(row["Delivery Status"]),
            order_status=str(row["Order Status"]),
            days_for_shipping_real=float(row["Days for shipping (real)"]),
            days_for_shipment_scheduled=float(row["Days for shipment (scheduled)"]),
            order_item_total=float(row["Order Item Total"]),
            product_name=str(row["Product Name"]),
            department=str(row["Department"]),
            customer_segment=str(row["Customer Segment"]),
            market=str(row["Market"])
        )
        
        return self.current_obs.model_dump()

    def step(self, action: str, reasoning: str = None) -> tuple[dict, float, bool, dict]:
        """
        Evaluates the action against the current observation, returning reward and done=True.
        """
        if self.current_obs is None:
            raise RuntimeError("Environment must be reset before calling step().")
            
        correct_action = get_correct_action(self.current_obs)
        reward = compute_reward(correct_action, action, self.current_obs)
        
        info = {
            "episode_id": self.episode_id,
            "action_taken": action,
            "correct_action": correct_action,
            "reasoning": reasoning or "",
            "reward": reward
        }
        
        logger.info(f"Episode: {self.episode_id} | Correct: {correct_action} | Taken: {action} | Reward: {reward}")
        
        # In a Contextual Bandit, the episode always ends after the first action.
        done = True
        obs_dump = self.current_obs.model_dump()
        
        # Clear state
        self.current_obs = None
        
        return obs_dump, reward, done, info
