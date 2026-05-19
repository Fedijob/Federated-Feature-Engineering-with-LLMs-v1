
import pandas as pd
import numpy as np
from utils.logger import log


def apply_features(X, feature_names, feature_defs):
    '''
    Apply a list of feature definitions to a dataset.
    
    Args:
        X:            Feature matrix (numpy array)
        feature_names: List of original column names
        feature_defs:  List of dicts with 'name' and 'expression' keys
    
    Returns:
        X_enhanced:       New numpy array with extra columns appended
        new_feature_names: Full list of column names including new ones
    '''
    if not feature_defs:
        return X, feature_names  # Nothing to add
    
    # Create a DataFrame so we can reference columns by name in expressions
    df = pd.DataFrame(X, columns=feature_names)
    
    # Build eval context: column values by name + numpy
    def make_context(df):
        ctx = {col: df[col].values for col in df.columns}
        ctx['np'] = np
        return ctx

    added = []
    for feat in feature_defs:
        name = feat['name']
        expr = feat['expression']
        
        try:
            # Use Python's eval() instead of df.eval() so that
            # np.log, np.sqrt, np.abs etc. are all available
            context = make_context(df)
            values = eval(expr, {"__builtins__": {}}, context)
            
            # Wrap in Series for easy cleanup
            values = pd.Series(values)
            
            # Replace infinite values and NaN with 0
            values = values.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            
            # Clip extreme values to prevent them dominating the model
            values = values.clip(-1e6, 1e6)
            
            df[name] = values
            added.append(name)
        
        except Exception as e:
            log(f'Skipping feature "{name}" (expression: {expr}): {e}', level='WARNING')
    
    new_names = list(feature_names) + added
    log(f'Applied {len(added)}/{len(feature_defs)} features successfully')
    return df.values, new_names