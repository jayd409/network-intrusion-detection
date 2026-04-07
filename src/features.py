import pandas as pd
import numpy as np

def engineer_features(df):
    """Encode categorical features and normalize numeric features."""
    df = df.copy()

    # Encode categorical variables
    protocol_map = {'tcp': 0, 'udp': 1, 'icmp': 2}
    service_map = {s: i for i, s in enumerate(df['service'].unique())}
    flag_map = {f: i for i, f in enumerate(df['flag'].unique())}

    df['protocol_type'] = df['protocol_type'].map(protocol_map)
    df['service'] = df['service'].map(service_map)
    df['flag'] = df['flag'].map(flag_map)

    # Create binary target: normal (0) vs attack (1)
    df['target'] = (df['label'] != 'normal').astype(int)

    # Engineered features
    df['bytes_ratio'] = df['src_bytes'] / (df['dst_bytes'] + 1)
    df['error_rate_combined'] = df['serror_rate']

    # Numeric columns to normalize
    numeric_cols = ['duration', 'src_bytes', 'dst_bytes', 'wrong_fragment',
                    'urgent', 'hot', 'num_failed_logins', 'num_compromised',
                    'count', 'srv_count', 'serror_rate', 'dst_host_count',
                    'bytes_ratio', 'error_rate_combined']

    # Z-score normalization
    for col in numeric_cols:
        mean = df[col].mean()
        std = df[col].std()
        if std > 0:
            df[col] = (df[col] - mean) / std
        else:
            df[col] = 0

    return df

def get_feature_names():
    """Return list of feature names for the model."""
    return ['duration', 'protocol_type', 'service', 'flag', 'src_bytes',
            'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
            'num_failed_logins', 'logged_in', 'num_compromised', 'count',
            'srv_count', 'serror_rate', 'dst_host_count', 'bytes_ratio',
            'error_rate_combined']
