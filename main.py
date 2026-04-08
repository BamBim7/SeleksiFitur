import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, chi2, f_classif, mutual_info_classif
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv("pima-indians-diabetes_with header.csv")

# bersihin nama kolom dari spasi
df.columns = df.columns.str.strip()

print("Kolom:", df.columns)

X = df.drop("Class", axis=1)
y = df["Class"]

# normalisasi (penting untuk KMeans)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# 2. FUNGSI CLUSTER + AKURASI
# =========================
def clustering_accuracy(X_data, y_true):
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    cluster = kmeans.fit_predict(X_data)

    # karena label cluster bisa terbalik, cek dua kemungkinan
    acc1 = accuracy_score(y_true, cluster)
    acc2 = accuracy_score(y_true, 1 - cluster)

    return max(acc1, acc2)

# =========================
# 3. BASELINE (tanpa seleksi fitur)
# =========================
print("=== TANPA SELEKSI FITUR ===")
acc = clustering_accuracy(X_scaled, y)
print("Akurasi:", acc)

# =========================
# 4. METODE SELEKSI FITUR
# =========================
results = []

def evaluate_fs(method_name, X_new, k):
    acc = clustering_accuracy(X_new, y)
    results.append((method_name, k, acc))
    print(f"{method_name} ({k} fitur) -> Akurasi: {acc:.4f}")

# =========================
# 5. FEATURE SELECTION (5 metode)
# =========================

# 1. Chi-Square
for k in [3, 5]:
    selector = SelectKBest(score_func=chi2, k=k)
    X_new = selector.fit_transform(abs(X), y)  # chi2 butuh non-negatif
    evaluate_fs("Chi-Square", X_new, k)

# 2. ANOVA (F-test)
for k in [3, 5]:
    selector = SelectKBest(score_func=f_classif, k=k)
    X_new = selector.fit_transform(X, y)
    evaluate_fs("ANOVA", X_new, k)

# 3. Mutual Information
for k in [3, 5]:
    selector = SelectKBest(score_func=mutual_info_classif, k=k)
    X_new = selector.fit_transform(X, y)
    evaluate_fs("Mutual Info", X_new, k)

# 4. RFE (Recursive Feature Elimination)
for k in [3, 5]:
    model = LogisticRegression(max_iter=1000)
    selector = RFE(model, n_features_to_select=k)
    X_new = selector.fit_transform(X, y)
    evaluate_fs("RFE", X_new, k)

# 5. PCA
for k in [3, 5]:
    pca = PCA(n_components=k)
    X_new = pca.fit_transform(X_scaled)
    evaluate_fs("PCA", X_new, k)

# =========================
# 6. TABEL HASIL
# =========================
print("\n=== PERBANDINGAN HASIL ===")
df_results = pd.DataFrame(results, columns=["Metode", "Jumlah Fitur", "Akurasi"])
print(df_results.sort_values(by="Akurasi", ascending=False))