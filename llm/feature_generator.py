# llm/feature_generator.py
# ─────────────────────────────────────────────────────
# Calls the OpenAI API to generate feature suggestions.
# Uses caching to avoid repeated API calls.
# ─────────────────────────────────────────────────────

import json
import re
from openai import OpenAI

from llm.prompt_builder import build_prompt
from utils.caching import get_cached_response, save_response
from utils.logger import log
from config import LLM_MODEL, LLM_TEMPERATURE, FEATURES_PER_CLIENT, TASK_DESCRIPTION

# Create an OpenAI client — it reads OPENAI_API_KEY from environment automatically
client = OpenAI()


def parse_json_response(text):
    '''
    Parse the LLM response as JSON.
    The LLM sometimes wraps JSON in markdown code blocks — we handle that.
    '''
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Try removing markdown code fences: ```json ... ```
    cleaned = re.sub(r'```(?:json)?\n?', '', text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    
    # Try extracting just the JSON array with regex
    match = re.search(r'\[.*?\]', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    
    log(f'Could not parse LLM response as JSON: {text[:100]}...', level='WARNING')
    return []  # Return empty list on failure


def generate_features(feature_names, X_local, client_id):
    '''
    Generate feature suggestions for one client using an LLM.
    
    Args:
        feature_names: List of column names
        X_local:       Local data matrix (for computing stats)
        client_id:     Which client this is (used for logging)
    
    Returns:
        List of feature dicts with keys: name, expression, rationale
    '''
    log(f'Generating features for client {client_id}...')
    
    # Build the prompt
    prompt = build_prompt(feature_names, X_local, TASK_DESCRIPTION, FEATURES_PER_CLIENT)
    
    # Check cache first — if we already called the API with this prompt, use saved response
    cached = get_cached_response(prompt)
    if cached is not None:
        log(f'  Using cached response for client {client_id}')
        return parse_json_response(cached)
    
    # Call the OpenAI API
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {'role': 'system', 'content': 'You are a data science expert. Always respond with valid JSON only.'},
                {'role': 'user',   'content': prompt}
            ],
            temperature=LLM_TEMPERATURE,
            max_tokens=1500
        )
        
        # Extract the text from the response
        response_text = response.choices[0].message.content.strip()
        
        # Save to cache for future runs
        save_response(prompt, response_text)
        
        # Parse and return the features
        features = parse_json_response(response_text)
        log(f'  Got {len(features)} features for client {client_id}')
        return features
    
    except Exception as e:
        log(f'  API call failed for client {client_id}: {e}', level='ERROR')
        return []  # Return empty list on failure
