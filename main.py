import numpy as np
from src.data import load_data
from src.features import engineer_features, get_feature_names
from src.random_forest import RandomForest
from src.analysis import evaluate, plot_confusion_matrix, plot_feature_importance, plot_attack_distribution, plot_detection_by_category
from src.utils import save_html
from src.database import save_to_db, query

print("Loading data...")
df = load_data()

# Save raw network traffic to SQLite
save_to_db(df, 'network_traffic')

print("Engineering features...")
df = engineer_features(df)

print("Preparing training/test split...")
train_size = int(0.7 * len(df))
df_train = df.iloc[:train_size].reset_index(drop=True)
df_test = df.iloc[train_size:].reset_index(drop=True)

feature_names = get_feature_names()
X_train = df_train[feature_names].values
y_train = df_train['target'].values
X_test = df_test[feature_names].values
y_test = df_test['target'].values

print(f"Training on {len(X_train)} records, testing on {len(X_test)} records")
print(f"Attack rate in test set: {y_test.mean():.1%}")

print("Training Random Forest (50 stumps)...")
model = RandomForest(n_trees=50, random_state=42)
model.fit(X_train, y_train)

print("Evaluating model...")
y_pred = model.predict(X_test)
metrics = evaluate(y_test, y_pred)

print(f"\nResults:")
print(f"  Accuracy: {metrics['accuracy']:.2%}")
print(f"  Precision: {metrics['precision']:.2%}")
print(f"  Recall: {metrics['recall']:.2%}")
print(f"  F1 Score: {metrics['f1']:.2%}")
print(f"  False Positive Rate: {metrics['fpr']:.2%}")

print("Generating visualizations...")
charts = [
    ("Confusion Matrix", plot_confusion_matrix(metrics['cm'])),
    ("Feature Importance", plot_feature_importance(model.feature_importances_)),
    ("Attack Type Distribution", plot_attack_distribution(df['label'].values)),
    ("Detection Accuracy by Category", plot_detection_by_category(df_test, y_pred))
]

kpis = [
    ("Total Records", f"{len(df):,}"),
    ("Detection Accuracy", f"{metrics['accuracy']:.1%}"),
    ("False Positive Rate", f"{metrics['fpr']:.1%}"),
    ("F1 Score", f"{metrics['f1']:.2f}")
]

print("Building HTML dashboard...")
save_html(charts, "Network Intrusion Detection", kpis, path='outputs/intrusion_dashboard.html')

# --- SQL Analytics (SQLite) ---
print("\n--- SQL Analytics (SQLite) ---")

# Attack vs normal traffic count
attack_summary = query("""
    SELECT label, COUNT(*) as count, ROUND(COUNT(*)*100.0/(SELECT COUNT(*) FROM network_traffic), 2) as percentage
    FROM network_traffic
    GROUP BY label ORDER BY count DESC
""")
print("\nAttack vs Normal Traffic Count:")
print(attack_summary.to_string(index=False))

# Attacks by protocol
attacks_by_protocol = query("""
    SELECT protocol_type, label, COUNT(*) as count
    FROM network_traffic
    WHERE label != 'normal'
    GROUP BY protocol_type, label ORDER BY count DESC
""")
print("\nAttacks by Protocol:")
print(attacks_by_protocol.to_string(index=False))

# Average packet size by traffic type
packet_size = query("""
    SELECT label,
           ROUND(AVG(src_bytes), 2) as avg_src_bytes,
           ROUND(AVG(dst_bytes), 2) as avg_dst_bytes,
           ROUND(AVG(src_bytes + dst_bytes), 2) as avg_total_bytes
    FROM network_traffic
    GROUP BY label ORDER BY avg_total_bytes DESC
""")
print("\nAverage Packet Size by Traffic Type:")
print(packet_size.to_string(index=False))

print("✓ Dashboard saved to outputs/intrusion_dashboard.html")
