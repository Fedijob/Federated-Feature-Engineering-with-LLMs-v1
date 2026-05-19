
# Saves LLM API responses to disk so we do not call the
# API multiple times for the same input.
import json    # Used to read/write JSON files 
import os      # Used to check if files exist
import hashlib 

from config import CACHE_PATH

def _load_cache():
    '''Load the cache from disk, or return empty dict if it does not exist.'''
    # Check if the cache file exists
    if os.path.exists(CACHE_PATH):
        # Open and read the JSON file
        with open(CACHE_PATH, 'r') as f:
            return json.load(f)  # json.load converts JSON text to Python dict
    return {}  # Return empty dictionary if file does not exist


def _save_cache(cache):
    '''Save the cache dictionary to disk as a JSON file.'''
    with open(CACHE_PATH, 'w') as f:
        # json.dump converts Python dict to JSON text
        # indent=2 makes the file human-readable
        json.dump(cache, f, indent=2)


def get_cache_key(prompt):
    '''
    Create a unique short identifier for a given prompt.
    We use MD5 hashing — it turns any text into a fixed-length string.
    Same input always gives same output.
    '''
    return hashlib.md5(prompt.encode()).hexdigest()


def get_cached_response(prompt):
    '''
    Check if we already have a saved response for this prompt.
    Returns the response string if found, or None if not.
    '''
    cache = _load_cache()
    key = get_cache_key(prompt)
    return cache.get(key)  # Returns None if key not in dict


def save_response(prompt, response):
    '''Save a new LLM response to the cache.'''
    cache = _load_cache()
    key = get_cache_key(prompt)
    cache[key] = response  # Add new entry
    _save_cache(cache)     # Write updated cache to disk
