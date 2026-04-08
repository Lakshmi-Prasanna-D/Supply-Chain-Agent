import os
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional

from supply_chain_env.env import MinimalEnv
from supply_chain_env.inference import get_action_for_observation
from supply_chain_env.simulation import run_simulation
from supply_chain_env.models import ActionRequest, Response

from openenv.core.env_server import create_fastapi_app
from supply_chain_env.env import MinimalEnv
from supply_chain_env.models import ActionRequest, Observation

# Creating the FastAPI server directly through Meta's OpenEnv core utility!
app = create_fastapi_app(
    env=lambda: MinimalEnv(),
    action_cls=ActionRequest,
    observation_cls=Observation
)

# We can keep our custom batch simulator endpoint as a bonus via the mounted app
from fastapi import APIRouter
from supply_chain_env.simulation import run_simulation

router = APIRouter()

@router.post("/simulate")
def simulate(iters: int = 100):
    env_instance = MinimalEnv()
    return run_simulation(env_instance, iters)

app.include_router(router)

