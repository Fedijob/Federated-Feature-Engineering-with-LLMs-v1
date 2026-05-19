# config.py
# ─────────────────────────────────────────────────────
# This file stores all configuration settings.
# Change values here to experiment with different setups.
# ─────────────────────────────────────────────────────

# ── FEDERATED LEARNING SETTINGS ──
NUM_CLIENTS = 5          # How many simulated clients (hospitals/banks/phones)
NUM_ROUNDS = 10          # How many communication rounds of FL training
LOCAL_EPOCHS = 5         # How many training passes each client does per round
LEARNING_RATE = 0.001    # How fast the model adjusts — smaller = slower but more stable
BATCH_SIZE = 32          # How many data samples processed at once (affects memory use)

# ── DATA SETTINGS ──
ALPHA = 0.5              # Controls how non-IID the data is.
                         # 0.1 = very skewed (extreme non-IID)
                         # 0.5 = moderately skewed (used in most papers)
                         # 10.0 = nearly identical across clients (close to IID)
TEST_SIZE = 0.2          # 20% of data held out for testing the final model
RANDOM_SEED = 42         # Fixed random seed so experiments are reproducible
                         # (42 is a convention in ML — any number works)

# ── LLM SETTINGS ──
LLM_MODEL = 'gpt-3.5-turbo'  # Which OpenAI model to use
                              # 'gpt-3.5-turbo' = cheaper and faster
                              # 'gpt-4'          = better features, costs more
FEATURES_PER_CLIENT = 5  # How many feature suggestions to request per client
TOP_K_FEATURES = 10      # How many features the server selects after aggregation
LLM_TEMPERATURE = 0.7    # Creativity of LLM (0=deterministic, 1=very creative)

# ── FILE PATHS ──
DATA_PATH = 'data/adult.csv'          # Where to save the downloaded dataset
CACHE_PATH = 'utils/llm_cache.json'   # Where to cache LLM responses
RESULTS_PATH = 'results/'             # Where to save plots and metrics

# ── DATASET COLUMNS ──
# These are the original feature columns in the Adult Income dataset
FEATURE_COLS = [
    'age', 'workclass', 'fnlwgt', 'education', 'education_num',
    'marital_status', 'occupation', 'relationship', 'race',
    'sex', 'capital_gain', 'capital_loss', 'hours_per_week'
]
TARGET_COL = 'label'  # The column we are trying to predict
TASK_DESCRIPTION = 'Binary classification: predict whether annual income exceeds $50,000'
