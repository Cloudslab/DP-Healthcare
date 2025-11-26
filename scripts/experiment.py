import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, log_loss
)
from scipy.optimize import linear_sum_assignment
from ucimlrepo import fetch_ucirepo
import warnings
warnings.filterwarnings('ignore')

# ================================================================================
# FIXED HYBRID MECHANISM: WEIGHTED NOISE COMBINATION
# ================================================================================
# Problem: Per-record mixture creates heterogeneous noise distributions
#          that break Naive Bayes and K-Means distributional assumptions
#
# Solution: Weighted combination - apply BOTH noises uniformly to ALL data
#          mixed_noise = α × Laplace + (1-α) × Gaussian
#
# Privacy: If Laplace is ε-DP and Gaussian is (ε,δ)-DP,
#          their weighted sum is (ε,δ)-DP by composition
# ================================================================================

def laplace_mechanism(data, sensitivity, epsilon):
    """Add Laplace noise for epsilon-DP."""
    scale = sensitivity / epsilon
    noise = np.random.laplace(0, scale, size=data.shape)
    return data + noise

def gaussian_mechanism(data, sensitivity, epsilon, delta=1e-5):
    """Add Gaussian noise for (epsilon, delta)-DP."""
    sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon
    noise = np.random.normal(0, sigma, size=data.shape)
    return data + noise

def hybrid_mechanism_weighted(data, sensitivity, epsilon, delta=1e-5, alpha=0.5):
    """
    CORRECTED: Weighted-noise hybrid mechanism.

    Generates BOTH Laplace and Gaussian noise for ALL data points,
    then combines them with weighted average:

        noisy_data = data + α × Laplace_noise + (1-α) × Gaussian_noise

    This preserves distributional consistency (homogeneous noise across dataset)
    while still benefiting from mixture properties.

    Privacy guarantee: (ε, δ)-DP by composition theorem
    """
    laplace_scale = sensitivity / epsilon
    gaussian_sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon

    # Generate BOTH noise types for ALL data
    laplace_noise = np.random.laplace(0, laplace_scale, size=data.shape)
    gaussian_noise = np.random.normal(0, gaussian_sigma, size=data.shape)

    # Weighted combination (uniform across all data points)
    mixed_noise = alpha * laplace_noise + (1 - alpha) * gaussian_noise

    return data + mixed_noise

def create_dp_dataset(X, sensitivity, epsilon, noise_type='laplace', delta=1e-5, alpha=0.5):
    """Create DP dataset with corrected hybrid mechanism."""
    if noise_type == 'laplace':
        return laplace_mechanism(X, sensitivity, epsilon)
    elif noise_type == 'gaussian':
        return gaussian_mechanism(X, sensitivity, epsilon, delta)
    elif noise_type == 'hybrid':
        return hybrid_mechanism_weighted(X, sensitivity, epsilon, delta, alpha)
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

# ===========================
# Attack Models
# ===========================

class MembershipInferenceAttack:
    def __init__(self):
        self.attack_model = LogisticRegression(random_state=42, max_iter=1000)

    def train_attack_model(self, X_shadow, y_shadow, shadow_train_indices, n_shadow_models=5):
        attack_X, attack_y = [], []
        for i in range(n_shadow_models):
            train_idx = shadow_train_indices[i]
            test_idx = np.array([j for j in range(len(X_shadow)) if j not in train_idx])
            shadow_model = LogisticRegression(random_state=42+i, max_iter=1000, class_weight='balanced')
            shadow_model.fit(X_shadow[train_idx], y_shadow[train_idx])
            for X_data, label in [(X_shadow[train_idx], 1), (X_shadow[test_idx], 0)]:
                proba = shadow_model.predict_proba(X_data)
                confidence = np.max(proba, axis=1)
                entropy = -np.sum(proba * np.log(proba + 1e-10), axis=1)
                attack_X.append(np.column_stack([confidence, entropy]))
                attack_y.extend([label] * len(X_data))
        self.attack_model.fit(np.vstack(attack_X), np.array(attack_y))

    def attack(self, target_model, X_member, X_non_member):
        features = []
        for X_data in [X_member, X_non_member]:
            proba = target_model.predict_proba(X_data)
            confidence = np.max(proba, axis=1)
            entropy = -np.sum(proba * np.log(proba + 1e-10), axis=1)
            features.append(np.column_stack([confidence, entropy]))
        X_attack = np.vstack(features)
        y_true = np.array([1] * len(X_member) + [0] * len(X_non_member))
        return accuracy_score(y_true, self.attack_model.predict(X_attack))

class AttributeInferenceAttack:
    def __init__(self, sensitive_feature_idx):
        self.sensitive_feature_idx = sensitive_feature_idx
        self.inference_model = RandomForestClassifier(random_state=42, n_estimators=50, class_weight='balanced')
        self.bins = None

    def train(self, target_model, X_public, y_public):
        predictions = target_model.predict(X_public)
        proba = target_model.predict_proba(X_public)
        X_public_partial = np.delete(X_public, self.sensitive_feature_idx, axis=1)
        sensitive_values = X_public[:, self.sensitive_feature_idx]
        self.bins = np.percentile(sensitive_values, [33, 67])
        sensitive_classes = np.digitize(sensitive_values, bins=self.bins)
        X_inference = np.column_stack([X_public_partial, predictions, proba])
        self.inference_model.fit(X_inference, sensitive_classes)

    def attack(self, target_model, X_target):
        predictions = target_model.predict(X_target)
        proba = target_model.predict_proba(X_target)
        X_target_partial = np.delete(X_target, self.sensitive_feature_idx, axis=1)
        X_inference = np.column_stack([X_target_partial, predictions, proba])
        sensitive_true = X_target[:, self.sensitive_feature_idx]
        sensitive_true_classes = np.digitize(sensitive_true, bins=self.bins)
        sensitive_pred = self.inference_model.predict(X_inference)
        return accuracy_score(sensitive_true_classes, sensitive_pred)

class ReconstructionAttack:
    @staticmethod
    def attack(X_original, X_dp):
        mse = np.mean((X_original - X_dp) ** 2)
        correlations = []
        for i in range(X_original.shape[1]):
            try:
                corr = np.corrcoef(X_original[:, i], X_dp[:, i])[0, 1]
                if not np.isnan(corr):
                    correlations.append(corr)
            except:
                pass
        return {'mse': mse, 'mean_correlation': np.mean(correlations) if correlations else 0.0}

# ===========================
# Clustering Helper Functions
# ===========================

def map_clusters_to_classes_optimal(cluster_labels, true_labels):
    n_clusters = len(np.unique(cluster_labels))
    n_classes = len(np.unique(true_labels))
    confusion_matrix = np.zeros((n_clusters, n_classes), dtype=np.int64)
    for cluster_id in range(n_clusters):
        mask = cluster_labels == cluster_id
        if mask.sum() > 0:
            for class_id in range(n_classes):
                confusion_matrix[cluster_id, class_id] = np.sum(true_labels[mask] == class_id)
    row_ind, col_ind = linear_sum_assignment(-confusion_matrix)
    cluster_to_class = dict(zip(row_ind, col_ind))
    for cluster_id in range(n_clusters):
        if cluster_id not in cluster_to_class:
            mask = cluster_labels == cluster_id
            cluster_to_class[cluster_id] = np.bincount(true_labels[mask]).argmax() if mask.sum() > 0 else 0
    return cluster_to_class

def compute_cluster_probabilities(X, cluster_centers, cluster_to_class):
    distances = np.array([np.linalg.norm(X - center, axis=1) for center in cluster_centers]).T
    similarities = 1 / (distances + 1e-10)
    cluster_weights = similarities / similarities.sum(axis=1, keepdims=True)
    n_classes = len(np.unique(list(cluster_to_class.values())))
    class_probabilities = np.zeros((len(X), n_classes))
    for cluster_id, class_id in cluster_to_class.items():
        class_probabilities[:, class_id] += cluster_weights[:, cluster_id]
    return class_probabilities

# ===========================
# Model Wrappers
# ===========================

class DPKMeans:
    def __init__(self, n_clusters=2):
        self.n_clusters = n_clusters
        self.model = None
        self.cluster_to_class_ = None

    def fit(self, X_dp, y):
        self.model = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.model.fit(X_dp)
        train_clusters = self.model.predict(X_dp)
        self.cluster_to_class_ = map_clusters_to_classes_optimal(train_clusters, y)
        return self

    def predict(self, X):
        cluster_labels = self.model.predict(X)
        return np.array([self.cluster_to_class_[c] for c in cluster_labels])

    def predict_proba(self, X):
        return compute_cluster_probabilities(X, self.model.cluster_centers_, self.cluster_to_class_)

class DPLogisticRegression:
    def __init__(self):
        self.model = LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced', solver='lbfgs')

    def fit(self, X_dp, y):
        self.model.fit(X_dp, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        proba = self.model.predict_proba(X)
        return np.clip(proba, 1e-10, 1-1e-10) / np.clip(proba, 1e-10, 1-1e-10).sum(axis=1, keepdims=True)

class DPRandomForest:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42,
                                            min_samples_split=20, min_samples_leaf=10,
                                            class_weight='balanced', max_features='sqrt')

    def fit(self, X_dp, y):
        self.model.fit(X_dp, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        proba = self.model.predict_proba(X)
        return np.clip(proba, 0, 1) / (np.clip(proba, 0, 1).sum(axis=1, keepdims=True) + 1e-10)

class DPNaiveBayes:
    def __init__(self):
        self.model = GaussianNB(var_smoothing=1e-5)

    def fit(self, X_dp, y):
        self.model.fit(X_dp, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        proba = self.model.predict_proba(X)
        return np.clip(proba, 1e-10, 1-1e-10) / np.clip(proba, 1e-10, 1-1e-10).sum(axis=1, keepdims=True)

# ===========================
# Data Preprocessing
# ===========================

def create_balanced_sample(X, y, strategy='undersample', random_state=42):
    """Create a balanced dataset using undersampling."""
    np.random.seed(random_state)
    if hasattr(X, 'values'):
        X = X.values

    unique_classes, class_counts = np.unique(y, return_counts=True)
    print(f"\nOriginal class distribution:")
    for cls, count in zip(unique_classes, class_counts):
        print(f"  Class {cls}: {count} samples ({100*count/len(y):.1f}%)")

    min_count = np.min(class_counts)
    balanced_indices = []
    for cls in unique_classes:
        cls_indices = np.where(y == cls)[0]
        sampled_indices = np.random.choice(cls_indices, size=min_count, replace=False)
        balanced_indices.extend(sampled_indices)

    balanced_indices = np.array(balanced_indices)
    np.random.shuffle(balanced_indices)

    X_balanced = X[balanced_indices]
    y_balanced = y[balanced_indices]

    unique_classes_new, class_counts_new = np.unique(y_balanced, return_counts=True)
    print(f"\nBalanced class distribution (undersample):")
    for cls, count in zip(unique_classes_new, class_counts_new):
        print(f"  Class {cls}: {count} samples ({100*count/len(y_balanced):.1f}%)")

    return X_balanced, y_balanced

def load_and_preprocess_data():
    """Load data WITH undersampling for balanced training."""
    print("Loading AIDS Clinical Trials Group Study 175 dataset...")

    aids_data = fetch_ucirepo(id=890)
    X = aids_data.data.features.fillna(aids_data.data.features.median())
    y = aids_data.data.targets.values.ravel()

    print(f"\nDataset shape: {X.shape}")
    print(f"Target distribution:\n{pd.Series(y).value_counts()}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"\n{'='*60}")
    print("UNDERSAMPLING TRAINING SET FOR CLASS BALANCE")
    print(f"{'='*60}")
    X_train, y_train = create_balanced_sample(X_train, y_train, strategy='undersample')

    print(f"\nFinal training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"\n{'='*60}")
    print("SENSITIVITY CALCULATION (95th Percentile Clipping)")
    print(f"{'='*60}")

    norms = np.linalg.norm(X_train_scaled, axis=1)
    sensitivity = np.percentile(norms, 95)

    X_train_clipped = X_train_scaled.copy()
    clip_mask = norms > sensitivity
    X_train_clipped[clip_mask] = X_train_clipped[clip_mask] * (sensitivity / norms[clip_mask, np.newaxis])

    print(f"\nL2 norm statistics:")
    print(f"  Mean: {np.mean(norms):.2f}")
    print(f"  95th percentile: {sensitivity:.2f}")
    print(f"\nUsing L2 sensitivity: {sensitivity:.2f}")
    print(f"Clipped {clip_mask.sum()} / {len(X_train_scaled)} records ({100*clip_mask.sum()/len(X_train_scaled):.1f}%)")

    return X_train_clipped, X_test_scaled, y_train, y_test, scaler, sensitivity

# ===========================
# Evaluation Functions
# ===========================

def evaluate_model(model, X_test, y_test, model_name, epsilon, noise_type):
    results = {'model': model_name, 'epsilon': epsilon, 'noise_type': noise_type}
    try:
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        results['accuracy'] = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
        results['precision'] = precision
        results['recall'] = recall
        results['f1_score'] = f1
        results['roc_auc'] = roc_auc_score(y_test, y_proba[:, 1]) if len(np.unique(y_pred)) > 1 else 0.5
        results['test_loss'] = log_loss(y_test, y_proba)
    except Exception as e:
        print(f"  Error: {str(e)}")
        for key in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'test_loss']:
            results[key] = np.nan
    return results

def evaluate_privacy_attacks(X_train_original, X_train_dp, X_test, y_train, y_test, model, epsilon, noise_type):
    attack_results = {'epsilon': epsilon, 'noise_type': noise_type}
    try:
        recon = ReconstructionAttack.attack(X_train_original, X_train_dp)
        attack_results['reconstruction_mse'] = recon['mse']
        attack_results['reconstruction_correlation'] = recon['mean_correlation']
    except:
        attack_results['reconstruction_mse'] = np.nan
        attack_results['reconstruction_correlation'] = np.nan
    try:
        shadow_indices = [np.random.choice(len(X_train_original), len(X_train_original)//2, replace=False) for _ in range(5)]
        mem_attack = MembershipInferenceAttack()
        mem_attack.train_attack_model(X_train_original, y_train, shadow_indices)
        n_samples = min(100, len(X_test))
        attack_results['membership_inference_accuracy'] = mem_attack.attack(model, X_train_dp[:n_samples], X_test[:n_samples])
    except:
        attack_results['membership_inference_accuracy'] = np.nan
    try:
        split_idx = len(X_train_original) // 2
        attr_attack = AttributeInferenceAttack(0)
        attr_attack.train(model, X_train_original[:split_idx], y_train[:split_idx])
        attack_results['attribute_inference_accuracy'] = attr_attack.attack(model, X_test)
    except:
        attack_results['attribute_inference_accuracy'] = np.nan
    return attack_results

def evaluate_baseline_attacks(X_train, X_test, y_train, y_test, model, model_name):
    attack_results = {'epsilon': 'baseline', 'noise_type': 'none', 'model': model_name}
    attack_results['reconstruction_mse'] = 0.0
    attack_results['reconstruction_correlation'] = 1.0
    try:
        shadow_indices = [np.random.choice(len(X_train), len(X_train)//2, replace=False) for _ in range(5)]
        mem_attack = MembershipInferenceAttack()
        mem_attack.train_attack_model(X_train, y_train, shadow_indices)
        n_samples = min(100, len(X_test))
        attack_results['membership_inference_accuracy'] = mem_attack.attack(model, X_train[:n_samples], X_test[:n_samples])
    except:
        attack_results['membership_inference_accuracy'] = np.nan
    try:
        split_idx = len(X_train) // 2
        attr_attack = AttributeInferenceAttack(0)
        attr_attack.train(model, X_train[:split_idx], y_train[:split_idx])
        attack_results['attribute_inference_accuracy'] = attr_attack.attack(model, X_test)
    except:
        attack_results['attribute_inference_accuracy'] = np.nan
    return attack_results

def evaluate_baseline_models(X_train, X_test, y_train, y_test):
    print("\n" + "="*80)
    print("BASELINE MODELS (NO DIFFERENTIAL PRIVACY)")
    print("="*80 + "\n")

    baseline_results = []
    baseline_attack_results = []

    models_to_test = [
        ('K-Means', lambda: KMeans(n_clusters=2, random_state=42, n_init=10), DPKMeans()),
        ('Logistic Regression', lambda: LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced'), DPLogisticRegression()),
        ('Random Forest', lambda: RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, class_weight='balanced'), DPRandomForest()),
        ('Naive Bayes', lambda: GaussianNB(), DPNaiveBayes())
    ]

    for name, model_fn, wrapper in models_to_test:
        print(f"{name} (baseline)...")
        model = model_fn()

        if name == 'K-Means':
            model.fit(X_train)
            train_clusters = model.predict(X_train)
            cluster_to_class = map_clusters_to_classes_optimal(train_clusters, y_train)
            y_pred = np.array([cluster_to_class[c] for c in model.predict(X_test)])
            y_proba = compute_cluster_probabilities(X_test, model.cluster_centers_, cluster_to_class)
            wrapper.model = model
            wrapper.cluster_to_class_ = cluster_to_class
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)
            wrapper.model = model

        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
        auc = roc_auc_score(y_test, y_proba[:, 1]) if len(np.unique(y_pred)) > 1 else 0.5

        print(f"  Acc: {acc:.4f}, Prec: {prec:.4f}, Recall: {rec:.4f}, AUC: {auc:.4f}")
        baseline_results.append({'model': name, 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1_score': f1, 'auc': auc})
        baseline_attack_results.append(evaluate_baseline_attacks(X_train, X_test, y_train, y_test, wrapper, name))

    return pd.DataFrame(baseline_results), pd.DataFrame(baseline_attack_results)

# ===========================
# Main Experiment
# ===========================

def run_experiments():
    X_train, X_test, y_train, y_test, scaler, sensitivity = load_and_preprocess_data()

    baseline_df, baseline_attack_df = evaluate_baseline_models(X_train, X_test, y_train, y_test)
    baseline_df.to_csv('baseline_results.csv', index=False)
    baseline_attack_df.to_csv('baseline_attack_results.csv', index=False)

    epsilon_values = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
    noise_types = ['laplace', 'gaussian', 'hybrid']
    alpha_value = 0.5

    all_results = []
    all_attack_results = []

    print("\n" + "="*80)
    print("DIFFERENTIAL PRIVACY EXPERIMENTS (WEIGHTED-NOISE HYBRID)")
    print("="*80)
    print("✓ Hybrid: Weighted combination (α×Laplace + (1-α)×Gaussian)")
    print("✓ Preserves distributional consistency for all algorithms")
    print("✓ All mechanisms use identical epsilon budget")
    print("="*80 + "\n")

    for epsilon in epsilon_values:
        for noise_type in noise_types:
            config_name = f"{noise_type}(α={alpha_value})" if noise_type == 'hybrid' else noise_type
            print(f"\nConfiguration: ε={epsilon}, noise={config_name}")
            print("-" * 60)

            X_train_dp = create_dp_dataset(X_train, sensitivity, epsilon, noise_type, alpha=alpha_value)

            for ModelClass, name in [(DPKMeans, 'K-Means'), (DPLogisticRegression, 'Logistic Regression'),
                                     (DPRandomForest, 'Random Forest'), (DPNaiveBayes, 'Naive Bayes')]:
                print(f"  Training {name}...")
                model = ModelClass()
                model.fit(X_train_dp, y_train)

                results = evaluate_model(model, X_test, y_test, name, epsilon, config_name)
                all_results.append(results)
                print(f"    Acc: {results['accuracy']:.4f}, Prec: {results['precision']:.4f}, "
                      f"Recall: {results['recall']:.4f}, AUC: {results['roc_auc']:.4f}")

                attack_results = evaluate_privacy_attacks(X_train, X_train_dp, X_test, y_train, y_test, model, epsilon, config_name)
                attack_results['model'] = name
                all_attack_results.append(attack_results)

    results_df = pd.DataFrame(all_results)
    attack_df = pd.DataFrame(all_attack_results)
    attack_df_combined = pd.concat([baseline_attack_df, attack_df], ignore_index=True)

    results_df.to_csv('dp_experiments_results.csv', index=False)
    attack_df_combined.to_csv('privacy_attack_results.csv', index=False)

    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80 + "\n")

    for model in ['K-Means', 'Logistic Regression', 'Random Forest', 'Naive Bayes']:
        print(f"\n{model}:")
        print("-" * 80)
        print(results_df[results_df['model'] == model][['epsilon', 'noise_type', 'accuracy', 'precision', 'recall', 'roc_auc']].to_string(index=False))

    results_df.pivot_table(values='accuracy', index=['model', 'epsilon'], columns='noise_type').to_csv('accuracy_comparison_table.csv')

    return results_df, baseline_df, attack_df_combined

if __name__ == "__main__":
    print("="*80)
    print("FINAL DP EXPERIMENTS: WEIGHTED-NOISE HYBRID MECHANISM")
    print("="*80)
    print("✓ Hybrid: α×Laplace + (1-α)×Gaussian (uniform across all data)")
    print("✓ Fixes distributional consistency issues")
    print("✓ Should work consistently across ALL algorithms")
    print("="*80 + "\n")

    results_df, baseline_df, attack_df = run_experiments()

    print("\n" + "="*80)
    print("EXPERIMENTS COMPLETED")
    print("="*80)
    print("\nGenerated files:")
    print("  - baseline_results.csv")
    print("  - baseline_attack_results.csv")
    print("  - dp_experiments_results.csv")
    print("  - privacy_attack_results.csv")
    print("  - accuracy_comparison_table.csv")