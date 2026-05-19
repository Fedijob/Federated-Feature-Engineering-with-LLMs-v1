# llm/feature_selector.py
# ─────────────────────────────────────────────────────
# Aggregates feature proposals from all clients,
# scores them by utility, and selects the best ones.
# ─────────────────────────────────────────────────────

import numpy as np
from collections import Counter
from sklearn.feature_selection import mutual_info_classif

from llm.feature_generator import generate_features
from llm.feature_applicator import apply_features
from config import FEATURES_PER_CLIENT, TOP_K_FEATURES
from utils.logger import log


def collect_all_proposals(client_datasets, feature_names):
    all_features = []
    for client_id, (X_local, _) in enumerate(client_datasets):
        proposals = generate_features(feature_names, X_local, client_id)
        for feat in proposals:
            feat['client_id'] = client_id
        all_features.extend(proposals)
        log(f'Client {client_id}: proposed {len(proposals)} features')
    log(f'Total proposals collected: {len(all_features)}')
    return all_features


def rank_and_select(all_features, X_train, y_train, feature_names):
    if not all_features:
        log('No features to select from!', level='WARNING')
        return []

    X_enhanced, all_col_names = apply_features(X_train, feature_names, all_features)

    n_original = len(feature_names)
    X_new_only = X_enhanced[:, n_original:]
    new_col_names = list(all_col_names[n_original:])

    if X_new_only.shape[1] == 0:
        return []

    # apply_features deduplicates columns in the matrix but all_col_names
    # may still contain the full list including duplicates — trim to match.
    n_cols = X_new_only.shape[1]
    if len(new_col_names) > n_cols:
        new_col_names = new_col_names[:n_cols]

    log('Computing mutual information scores...')
    mi_scores = mutual_info_classif(X_new_only, y_train, random_state=42)

    name_counts = Counter(f['name'] for f in all_features)

    seen_names = set()
    scored_features = []
    for i, col_name in enumerate(new_col_names):
        if col_name in seen_names:
            continue
        seen_names.add(col_name)

        feat_def = next((f for f in all_features if f['name'] == col_name), None)
        if feat_def is None:
            continue

        freq = name_counts[col_name]
        freq_bonus = 1.0 + 0.2 * (freq - 1)
        total_score = mi_scores[i] * freq_bonus

        scored_features.append({
            'feature':     feat_def,
            'mi_score':    mi_scores[i],
            'frequency':   freq,
            'total_score': total_score
        })

    scored_features.sort(key=lambda x: x['total_score'], reverse=True)
    selected = [item['feature'] for item in scored_features[:TOP_K_FEATURES]]

    log(f'Selected top {len(selected)} features:')
    for item in scored_features[:TOP_K_FEATURES]:
        log(f'  {item["feature"]["name"]}: MI={item["mi_score"]:.4f}, freq={item["frequency"]}, score={item["total_score"]:.4f}')

    return selected