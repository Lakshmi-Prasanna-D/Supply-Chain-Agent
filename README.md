# Supply Chain RL Environment Agent

An AI-powered Supply Chain Contextual Bandit Environment designed for the Meta Scalar Hackathon.

## Purpose
Simulates a decision-making agent that reads supply chain tracking schemas and utilizes the `gemini-2.0-flash` Model to determine corrective actions and justify its logic (Explainable AI payload).

## Running App

1. Add your AI API key in `.env`:
`GEMINI_API_KEY=your_key`

2. Re-run generator to mock data:
`python generate_mock_data.py`

3. Start API via Docker or Locally
```bash
uvicorn server.app:app --reload
```

## Structure
* `supply_chain_env/`: Internal isolated contextual bandit mapping.
* `server/`: Exposes standard endpoints `/reset` and `/step`. Includes `/simulate` for batch KPI generation.
