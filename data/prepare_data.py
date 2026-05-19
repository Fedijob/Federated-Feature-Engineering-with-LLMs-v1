# data/prepare_data.py
# ─────────────────────────────────────────────────────
# Downloads the Adult Income dataset, cleans it, encodes
# categorical columns, and saves a train/test split.
# ─────────────────────────────────────────────────────

import pandas as pd                          # For reading and manipulating tabular data
import numpy as np                           # For numerical operations
from sklearn.preprocessing import LabelEncoder, StandardScaler
# LabelEncoder: converts text categories to numbers  (e.g. 'Male' -> 0, 'Female' -> 1)
# StandardScaler: normalises numbers to have mean=0, std=1
from sklearn.model_selection import train_test_split
# train_test_split: splits data into a training set and a test set

from config import FEATURE_COLS, TARGET_COL, TEST_SIZE, RANDOM_SEED, DATA_PATH
from utils.logger import log


def load_and_prepare():
    '''
    Download, clean, and prepare the Adult Income dataset.
    Returns: X_train, X_test, y_train, y_test, feature_names
    '''
    log('Downloading Adult Income dataset...')
    
    # The dataset is hosted online — pandas can read CSVs directly from URLs
    url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data'
    
    # Column names are not in the file — we provide them manually
    col_names = [
        'age', 'workclass', 'fnlwgt', 'education', 'education_num',
        'marital_status', 'occupation', 'relationship', 'race', 'sex',
        'capital_gain', 'capital_loss', 'hours_per_week', 'native_country', 'income'
    ]
    
    # Read the CSV file
    # na_values=' ?' tells pandas to treat ' ?' as a missing value
    # skipinitialspace=True removes leading spaces from values
    df = pd.read_csv(url, names=col_names, na_values=' ?', skipinitialspace=True)
    log(f'Loaded {len(df)} rows')
    
    # Remove rows with missing values
    # Without this, many ML algorithms will crash on NaN (Not a Number) values
    df.dropna(inplace=True)  # inplace=True modifies df directly
    log(f'After removing missing values: {len(df)} rows')
    
    # Create the target column (what we are predicting)
    # Convert '>50K' to 1 and '<=50K' to 0
    df['label'] = (df['income'].str.strip() == '>50K').astype(int)
    # .str.strip() removes whitespace, .astype(int) converts True/False to 1/0
    
    # Encode categorical (text) columns as numbers
    # ML models only work with numbers, not text
    categorical_cols = [
        'workclass', 'education', 'marital_status', 'occupation',
        'relationship', 'race', 'sex', 'native_country'
    ]
    le = LabelEncoder()
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col].astype(str))
        # fit_transform: learns the encoding AND applies it in one step
    
    # Select only the feature columns we want to use
    X = df[FEATURE_COLS].values  # .values converts DataFrame to a numpy array
    y = df[TARGET_COL].values
    
    # Normalise features: transform all numbers to have mean=0 and std deviation=1
    # This is important because features have very different scales:
    # age is 18-90, capital_gain can be 0-99999
    # Without normalisation, large-scale features dominate the model
    scaler = StandardScaler()
    X = scaler.fit_transform(X)  # fit learns the mean/std, transform applies it
    
    # Split into training set (80%) and test set (20%)
    # The test set is set aside and NEVER used during training
    # We use it only to evaluate the final model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,      # 0.2 = 20% for testing
        random_state=RANDOM_SEED, # Fixed seed = same split every time you run
        stratify=y                # Ensures class balance is preserved in both sets
    )
    
    log(f'Training set: {len(X_train)} samples | Test set: {len(X_test)} samples')
    log(f'Positive class rate: {y_train.mean():.2%} (earns >$50k)')
    
    return X_train, X_test, y_train, y_test, FEATURE_COLS
