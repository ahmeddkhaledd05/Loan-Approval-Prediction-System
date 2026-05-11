import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.tree import plot_tree
from scipy.stats import chi2_contingency
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
    silhouette_score
)
from sklearn.decomposition import PCA

# 1) Load Data
CSV_PATH = r"C:\Users\midok\Downloads\loan_approval.csv"
df = pd.read_csv(CSV_PATH)
print("Columns:", df.columns.tolist())

# 2) Pre-processing

# loan_approved: True/False → 1/0
if 'loan_approved' in df.columns:
    df['loan_approved'] = df['loan_approved'].astype(int)

df.drop_duplicates(inplace=True)

cat_cols = df.select_dtypes(include='object').columns.tolist()
num_cols = df.select_dtypes(include=np.number).columns.tolist()

for c in cat_cols:
    df[c].fillna(df[c].mode()[0], inplace=True)
for c in num_cols:
    df[c].fillna(df[c].median(), inplace=True)

print("\nNull values after preprocessing:\n", df.isnull().sum())
print("\nBasic statistics:\n", df.describe())
print("\nShape:", df.shape)
print(df.head())

# Plots: Income Distribution
plt.figure(figsize=(7, 4))
plt.hist(df['income'], bins=25, color='skyblue', edgecolor='black')
plt.title('Income Distribution')
plt.xlabel('Income')
plt.ylabel('Applicants')
plt.tight_layout()
plt.show()

# Income vs Loan Amount
plt.figure(figsize=(7, 4))
plt.scatter(df['income'], df['loan_amount'], alpha=0.6, color='blue', edgecolor='k')
plt.title('Income vs Loan Amount')
plt.xlabel('Income')
plt.ylabel('Loan Amount')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Loan Approval Counts
if 'loan_approved' in df.columns:
    df['loan_approved'].value_counts().plot(kind='bar', color=['red', 'green'])
    plt.title('Loan Approval Counts')
    plt.xlabel('Approved (1=Yes / 0=No)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

# Correlation Matrix (raw)
corr = df.select_dtypes(include=np.number).corr()
plt.figure(figsize=(8, 6))
plt.imshow(corr, cmap='viridis')
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title('Correlation Matrix')
plt.tight_layout()
plt.show()

df.to_csv("loan_data_cleaned.csv", index=False)
print("Saved cleaned data")

# 3) Outlier Detection
outliers_info = {}
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    outliers_info[col] = {"lower": lower, "upper": upper, "count": len(outliers)}
    print(f"\nColumn `{col}`: lower={lower:.2f}, upper={upper:.2f}, outliers={len(outliers)}")

    plt.figure(figsize=(6, 4))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot for {col}")
    plt.tight_layout()
    plt.show()

df_no_outliers = df.copy()
for col, info in outliers_info.items():
    df_no_outliers = df_no_outliers[
        (df_no_outliers[col] >= info["lower"]) &
        (df_no_outliers[col] <= info["upper"])
    ]

print("\nShape before removing outliers:", df.shape)
print("Shape after  removing outliers:", df_no_outliers.shape)

# 4) Correlation Matrix (after outlier removal)
corr = df_no_outliers.select_dtypes(include=np.number).corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, vmin=-1, vmax=1, cmap='coolwarm', annot_kws={'size': 10})
plt.title("Correlation Matrix (No Outliers)")
plt.tight_layout()
plt.show()

# Chi-Square Test
categorical_cols = ['city', 'loan_approved']
df_chi = df.copy()
df_chi[categorical_cols] = df_chi[categorical_cols].astype(str)

print("\n===== Chi-Square Test Results =====\n")
for col1 in categorical_cols:
    for col2 in categorical_cols:
        if col1 != col2:
            table = pd.crosstab(df_chi[col1], df_chi[col2])
            chi2, p, dof, expected = chi2_contingency(table)
            print(f"--- {col1} vs {col2} ---")
            print("Chi-Square:", chi2)
            print("p-value:", p)
            print("Degrees of freedom:", dof)
            print()
# 5) Feature Selection
target_col = 'loan_approved'
corr_with_target = corr[target_col].abs().sort_values(ascending=False)
print("\nCorrelation with target:\n", corr_with_target)

threshold = 0.1
selected_features = corr_with_target[corr_with_target > threshold].index.drop(target_col).tolist()
print(f"\nSelected features (corr > {threshold}):", selected_features)

# Remove highly correlated features (>0.9)
feature_corr_matrix = corr[selected_features].loc[selected_features].abs()
upper_tri = feature_corr_matrix.where(
    np.triu(np.ones(feature_corr_matrix.shape), k=1).astype(bool)
)
to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > 0.9)]
print("Features dropped (high inter-correlation):", to_drop)

final_features = [f for f in selected_features if f not in to_drop]
print("Final features:", final_features)

X = df_no_outliers[final_features]
y = df_no_outliers[target_col]
print("X shape:", X.shape, " | y shape:", y.shape)

# 6) Decision Tree
dt_features = ["credit_score", "income"]
X_dt = df[dt_features]
y_dt = df["loan_approved"]

X_train, X_test, y_train, y_test = train_test_split(X_dt, y_dt, test_size=0.2, random_state=1)
clf = DecisionTreeClassifier(max_depth=3)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("\n--- Decision Tree ---")
print("Accuracy:", metrics.accuracy_score(y_test, y_pred))

plt.figure(figsize=(40, 20))
plot_tree(clf, feature_names=dt_features, filled=True, rounded=True, fontsize=8)
plt.title("Decision Tree")
plt.show()

# 7) Naive Bayes
nb_features = ['income', 'credit_score', 'loan_amount', 'years_employed', 'points']
X_nb = df[nb_features]
y_nb = df["loan_approved"]

X_train, X_test, y_train, y_test = train_test_split(X_nb, y_nb, test_size=0.2, random_state=42)

nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
y_pred = nb_model.predict(X_test)

print("\n--- Naive Bayes ---")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score :", f1_score(y_test, y_pred, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 8) KMeans Clustering
df_cluster = df.copy()

numeric_cols_cl = df_cluster.select_dtypes(include=[np.number]).columns.tolist()
cat_cols_cl     = df_cluster.select_dtypes(include=['object', 'category']).columns.tolist()

imputer_num = SimpleImputer(strategy='median')
df_cluster[numeric_cols_cl] = imputer_num.fit_transform(df_cluster[numeric_cols_cl])

imputer_cat = SimpleImputer(strategy='most_frequent')
df_cluster[cat_cols_cl] = imputer_cat.fit_transform(df_cluster[cat_cols_cl])

le = LabelEncoder()
for c in cat_cols_cl:
    df_cluster[c] = le.fit_transform(df_cluster[c])

X_cl = df_cluster.copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cl)

k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(X_scaled)
df_cluster['cluster'] = clusters

print("\n--- KMeans Cluster Means ---")
print(df_cluster.groupby('cluster').mean())
print("\nCluster Counts:\n", df_cluster['cluster'].value_counts())

# Elbow Method
inertia = []
K_range = range(1, 10)
for k_ in K_range:
    km = KMeans(n_clusters=k_, random_state=42)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure()
plt.plot(K_range, inertia, marker='o')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.tight_layout()
plt.show()

# Silhouette Score
silhouette = []
K_range2 = range(2, 10)
for k_ in K_range2:
    km = KMeans(n_clusters=k_, random_state=42)
    labels = km.fit_predict(X_scaled)
    silhouette.append(silhouette_score(X_scaled, labels))

plt.figure()
plt.plot(K_range2, silhouette, marker='o')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Analysis')
plt.tight_layout()
plt.show()

# PCA Scatter
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='tab10')
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title("K-Means Clusters (PCA-Reduced)")
plt.colorbar(label='Cluster')
plt.tight_layout()
plt.show()

# 9) Linear Regression
df_lr = pd.read_csv(CSV_PATH)
df_lr['loan_approved'] = df_lr['loan_approved'].astype(int)
df_lr = df_lr.dropna(subset=['loan_approved'])

le_lr = LabelEncoder()
for col in df_lr.select_dtypes(include=['object']).columns:
    df_lr[col] = le_lr.fit_transform(df_lr[col])

X_lr = df_lr.drop('loan_approved', axis=1)
y_lr = df_lr['loan_approved']

X_train, X_test, y_train, y_test = train_test_split(X_lr, y_lr, test_size=0.2, random_state=42)

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

print("\n--- Linear Regression ---")
print("MSE    :", mean_squared_error(y_test, y_pred_lr))
print("R² Score:", r2_score(y_test, y_pred_lr))

# 10) Evaluation Matrix (Decision Tree)
df_eval = pd.read_csv(CSV_PATH)
df_eval['loan_approved'] = df_eval['loan_approved'].astype(int)
df_eval = df_eval[["credit_score", "income", "loan_approved"]].dropna()

X_ev = df_eval[["credit_score", "income"]]
y_ev = df_eval["loan_approved"]

X_train, X_test, y_train, y_test = train_test_split(X_ev, y_ev, test_size=0.2, random_state=42)

dt_eval = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_eval.fit(X_train, y_train)
y_pred_ev = dt_eval.predict(X_test)

print("\n--- Evaluation Matrix (Decision Tree) ---")
print("Accuracy :", accuracy_score(y_test, y_pred_ev))
print("Precision:", precision_score(y_test, y_pred_ev, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred_ev, zero_division=0))
print("F1 Score :", f1_score(y_test, y_pred_ev, zero_division=0))

cm_ev = confusion_matrix(y_test, y_pred_ev)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_ev)
disp.plot(cmap="viridis", colorbar=True)
plt.title("Confusion Matrix Heatmap")
plt.tight_layout()
plt.show()

# Save final outputs
df_no_outliers.to_csv("loan_data_no_outliers.csv", index=False)
df.to_csv("loan_data_cleaned.csv", index=False)
print("\nSaved: loan_data_cleaned.csv & loan_data_no_outliers.csv")