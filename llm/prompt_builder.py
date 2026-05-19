# llm/prompt_builder.py
# ─────────────────────────────────────────────────────
# Builds the prompt that gets sent to the LLM.
# Good prompt design is crucial for good feature quality.
# ─────────────────────────────────────────────────────

import pandas as pd
import numpy as np


def compute_local_stats(X_local, feature_names):
    '''
    Compute summary statistics for local data.
    We share statistics, NOT the raw data — this is privacy-preserving.
    
    Returns a dict: {column_name: {mean, std, min, max, median}}
    '''
    df = pd.DataFrame(X_local, columns=feature_names)
    stats = {}
    for col in feature_names:
        stats[col] = {
            'mean':   round(float(df[col].mean()), 4),
            'std':    round(float(df[col].std()),  4),
            'min':    round(float(df[col].min()),  4),
            'max':    round(float(df[col].max()),  4),
            'median': round(float(df[col].median()), 4)
        }
    return stats


def build_prompt(feature_names, X_local, task_description, n_features):
    '''
    Build a detailed prompt for feature generation.
    
    Args:
        feature_names:    List of original column names
        X_local:          Local data (used to compute statistics)
        task_description: String describing the ML task
        n_features:       How many features to request
    '''
    # Compute statistics without sharing raw data
    stats = compute_local_stats(X_local, feature_names)
    
    # Format stats as readable text for the prompt
    stats_lines = []
    for col, s in stats.items():
        line = (f'  {col}: mean={s["mean"]}, std={s["std"]}, '
                f'min={s["min"]}, max={s["max"]}')
        stats_lines.append(line)
    stats_text = '\n'.join(stats_lines)
    
    columns_text = ', '.join(feature_names)
    
    # The prompt — every word here matters
    prompt = f'''You are an expert data scientist specialising in feature engineering for tabular data.

TASK: {task_description}

DATASET COLUMNS: {columns_text}

LOCAL DATA STATISTICS (aggregated — raw data is private):
{stats_text}

Generate exactly {n_features} new features that will improve model performance.

STRICT RULES:
1. Each feature expression must use ONLY the column names listed above
2. Use ONLY these operations: +, -, *, /, **, np.log, np.sqrt, np.abs
3. Avoid division by zero: add 1e-8 to any denominator
4. Features must be mathematically valid and interpretable
5. Respond ONLY with a valid JSON array — no explanations, no markdown, no extra text

REQUIRED OUTPUT FORMAT (JSON array only):
[
  {{
    "name": "feature_name_here",
    "expression": "col_a * col_b / (col_c + 1e-8)",
    "rationale": "One sentence explaining why this feature may help"
  }}
]
'''
    return prompt
