import os
import json
import logging
from google import genai
from google.genai import types
from supply_chain_env.models import Response

logger = logging.getLogger("supply_chain_env.client")

def get_genai_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        api_key = os.environ.get("GOOGLE_API_KEY") 
    if not api_key:
        logger.warning("No Gemini API key found in GOOGLE_API_KEY or GEMINI_API_KEY")
    return genai.Client(api_key=api_key)

def call_gemini(system_prompt: str, user_prompt: str, model: str = "gemini-2.0-flash") -> Response:
    client = get_genai_client()
    try:
        response = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=Response,
                temperature=0.1
            )
        )
        # Parse the output into our Response model
        # response.text should be valid JSON matching the schema
        data = json.loads(response.text)
        return Response(**data)
    except Exception as e:
        logger.error(f"Gemini API call failed: {e}")
        # Fallback response so the flow doesn't crash completely
        return Response(
            action="do_nothing",
            reasoning=f"Error generating response: {str(e)}"
        )
