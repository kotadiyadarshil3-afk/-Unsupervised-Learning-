<div align="center">

# 🛍️ Mall Customer Segmentation

### Unsupervised Machine Learning with K-Means, Hierarchical Clustering & DBSCAN

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Clustering-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success)

*Grouping 200 mall customers by income and spending behaviour to power targeted marketing.*

</div>

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Business Objective](#-business-objective)
3. [Dataset](#-dataset)
4. [Project Workflow](#-project-workflow)
5. [Repository Structure](#-repository-structure)
6. [Tech Stack](#-tech-stack)
7. [Task 1 – Data Loading & EDA](#task-1--data-loading--exploratory-data-analysis)
8. [Task 2 – Feature Scaling & Selection](#task-2--feature-scaling--feature-selection)
9. [Task 3 – K-Means Clustering](#task-3--k-means-clustering)
10. [Task 4 – Hierarchical Clustering](#task-4--agglomerative-hierarchical-clustering)
11. [Task 5 – DBSCAN](#task-5--dbscan-clustering)
12. [Task 6 – Comparison & Business Insights](#task-6--algorithm-comparison--business-insights)
13. [Key Results](#-key-results)
14. [How to Run](#-how-to-run)
15. [Limitations & Future Work](#-limitations--future-work)
16. [Author](#-author)

---

## 📌 Project Overview

This project applies **three unsupervised clustering algorithms** to the Mall Customers dataset to discover natural customer segments. Each algorithm is tuned, visualised, profiled and evaluated using the **Silhouette Score**, and the results are translated into **actionable marketing recommendations** for mall management.

| Item | Detail |
|---|---|
| **Problem type** | Unsupervised learning – clustering |
| **Algorithms** | K-Means, Agglomerative (Ward), DBSCAN |
| **Features used for clustering** | Annual Income, Spending Score (standardised) |
| **Evaluation metric** | Silhouette Score |
| **Notebook** | `main.ipynb` |

---

## 🎯 Business Objective

> **How can a mall identify distinct groups of customers so it can design targeted offers, loyalty programs and promotions instead of one-size-fits-all marketing?**

Customer segmentation helps management to:

- Identify **high-value customers** worth rewarding and retaining
- Find **high-potential customers** (high income, low spending) to convert
- Design **budget-friendly offers** for price-sensitive shoppers
- Choose the **right clustering algorithm** for a reliable, explainable segmentation

---

## 📂 Dataset

**File:** `Mall_Customers.csv` &nbsp;|&nbsp; **Shape:** 200 rows × 5 columns &nbsp;|&nbsp; **Missing values:** 0

| Column | Type | Description |
|---|---|---|
| `CustomerID` | int | Unique customer identifier (dropped before modelling) |
| `Gender` | categorical | Male / Female (112 Female, 88 Male) |
| `Age` | int | Customer age (18 – 70, mean ≈ 38.9) |
| `Annual Income (k$)` | int | Annual income in thousand dollars (15 – 137, mean ≈ 60.6) |
| `Spending Score (1-100)` | int | Score assigned by the mall based on spending behaviour (1 – 99, mean ≈ 50.2) |

---

## 🔄 Project Workflow

```mermaid
flowchart TD
    A[📥 Load Mall_Customers.csv] --> B[🔍 EDA<br/>distributions, pairplot, correlation]
    B --> C[🧹 Preprocessing<br/>rename, drop ID, encode Gender]
    C --> D[⚖️ StandardScaler<br/>+ select Income & Spending Score]
    D --> E1[K-Means<br/>Elbow + Silhouette → K=5]
    D --> E2[Hierarchical<br/>Dendrogram → 5 clusters]
    D --> E3[DBSCAN<br/>k-distance + grid search]
    E1 --> F[📊 Cluster profiling]
    E2 --> F
    E3 --> F
    F --> G[⚖️ Compare algorithms<br/>Silhouette Score]
    G --> H[💡 Business insights<br/>& recommendations]
```

---

## 🗂️ Repository Structure

```
mall-customer-segmentation/
│
├── Mall_Customers.csv      # Dataset
├── main.ipynb              # Complete analysis notebook
├── README.md               # Project documentation
└── images/                 # Figures exported from the notebook
    ├── 01_age_distribution.png
    ├── ...
    └── 14_algorithm_comparison.png
```

---

## 🧰 Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine learning | scikit-learn (`KMeans`, `AgglomerativeClustering`, `DBSCAN`, `NearestNeighbors`, `StandardScaler`, `LabelEncoder`, `silhouette_score`) |
| Hierarchical analysis | SciPy (`linkage`, `dendrogram`) |
| Environment | Jupyter Notebook |

---

## 🔧 Setup: Import Libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from scipy.cluster.hierarchy import dendrogram, linkage
```

---

# Task 1 – Data Loading & Exploratory Data Analysis

### 🎯 Objective
Understand the structure and quality of the data, prepare it for modelling, and look for patterns that suggest natural customer groups.

### 1.1 Load the dataset
```python
df = pd.read_csv('Mall_Customers.csv')

df.head()
df.info()
df.describe()
df.isnull().sum()
```
**Explanation:** `info()` confirms 200 entries and correct data types, `describe()` gives summary statistics, and `isnull().sum()` verifies there are **no missing values**.

### 1.2 Rename & drop columns
```python
df.rename(columns={
    "Annual Income (k$)": "Annual_Income",
    "Spending Score (1-100)": "Spending_Score"
}, inplace=True)

df.drop("CustomerID", axis=1, inplace=True)
```
**Explanation:** Column names with spaces and symbols are awkward to use in code, so they are renamed. `CustomerID` is only an identifier and carries no behavioural signal, so it is dropped.

### 1.3 Encode Gender
```python
le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])
```
**Explanation:** Machine-learning algorithms need numeric input. `LabelEncoder` converts Female → `0` and Male → `1`.

### 1.4 Univariate distributions
```python
plt.figure(figsize=(7, 4))
sns.histplot(df["Age"], bins=20, kde=True)
plt.title("Age Distribution")
plt.show()
# Same pattern repeated for Annual_Income and Spending_Score
```

| Age | Annual Income | Spending Score |
|:---:|:---:|:---:|
| ![Age](images/01_age_distribution.png) | ![Income](images/02_income_distribution.png) | ![Spending](images/03_spending_distribution.png) |

**Explanation:** Histograms with a KDE curve show the shape, spread and skew of each variable on its own.

### 1.5 Pairplot & correlation heatmap
```python
sns.pairplot(df)
plt.show()

plt.figure(figsize=(8, 5))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()
```

![Pairplot](images/04_pairplot.png)
![Correlation heatmap](images/05_correlation_heatmap.png)

**Explanation:** The pairplot visualises every pair of features and reveals visible groupings in the **Annual Income vs Spending Score** plane. The heatmap shows that Income and Spending Score are almost uncorrelated (≈ 0.01), which is exactly why clusters (rather than a linear trend) emerge between them. Age has a mild negative correlation with Spending Score (≈ −0.33).

### 📝 EDA Summary
- 200 customers, 4 features after removing `CustomerID`, **no missing values**
- Annual Income and Spending Score are the most useful features for segmentation
- Income and Spending Score are uncorrelated, so groups are non-linear "blobs" rather than a trend line

---

# Task 2 – Feature Scaling & Feature Selection

### 🎯 Objective
Put features on a comparable scale so no single feature dominates distance-based algorithms, and choose the two features used for clustering.

### 2.1 Standard scaling
```python
scaler = StandardScaler()

df_scaled = df.copy()
df_scaled[["Age", "Annual_Income", "Spending_Score"]] = scaler.fit_transform(
    df[["Age", "Annual_Income", "Spending_Score"]]
)
```

### 2.2 Select the 2-feature subset
```python
df_2f = df_scaled[["Annual_Income", "Spending_Score"]].copy()
print("Shape:", df_2f.shape)   # (200, 2)
```

### 2.3 Why scaling matters
- `StandardScaler` transforms each feature to **mean ≈ 0** and **standard deviation ≈ 1**
- K-Means, hierarchical clustering and DBSCAN all rely on **distance calculations**
- Without scaling, the feature with the larger numeric range would dominate the distance and distort the clusters

---

# Task 3 – K-Means Clustering

### 🎯 Objective
Find the best number of clusters (K), train K-Means, and profile each customer segment.

### 3.1 Elbow method
```python
inertia = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(df_2f)
    inertia.append(kmeans.inertia_)

plt.plot(range(1, 11), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.show()
```
![Elbow](images/06_elbow_method.png)

**Explanation:** Inertia is the within-cluster sum of squared distances. The "elbow" is where adding more clusters stops giving a big improvement.

### 3.2 Silhouette score
```python
silhouette_scores = []
for k in range(2, 11):
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(df_2f)
    silhouette_scores.append(silhouette_score(df_2f, labels))
```
![Silhouette](images/07_silhouette_scores.png)

| K | 2 | 3 | 4 | **5** | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| Silhouette | 0.321 | 0.467 | 0.494 | **0.555** | 0.540 | 0.528 | 0.455 | 0.457 | 0.443 |

**Explanation:** The silhouette score (−1 to +1) measures how well-separated clusters are. **K = 5 gives the highest score (0.555)** and agrees with the elbow, so K = 5 is chosen.

### 3.3 Fit the final model
```python
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["KMeans_Cluster"] = kmeans.fit_predict(df_2f)
kmeans_centers = kmeans.cluster_centers_
```

### 3.4 Visualise the clusters
```python
sns.scatterplot(x="Annual_Income", y="Spending_Score", hue="KMeans_Cluster",
                data=df_2f.assign(KMeans_Cluster=df["KMeans_Cluster"]),
                palette="Set1", s=200)
plt.scatter(kmeans_centers[:, 0], kmeans_centers[:, 1],
            color="black", marker="X", s=200, label="Centroids")
```
![K-Means clusters](images/08_kmeans_clusters.png)

### 3.5 Cluster profile
```python
cluster_profile = df.groupby("KMeans_Cluster")[
    ["Age", "Annual_Income", "Spending_Score"]
].mean().sort_values(by="Spending_Score", ascending=False)
```

| Cluster | Avg Age | Avg Income (k$) | Avg Spending Score | Customers | Segment |
|:---:|:---:|:---:|:---:|:---:|---|
| 1 | 32.7 | 86.5 | 82.1 | 39 | 💎 High Income – High Spending |
| 2 | 25.3 | 25.7 | 79.4 | 22 | 🎯 Low Income – High Spending |
| 0 | 42.7 | 55.3 | 49.5 | 81 | ⚖️ Medium Income – Medium Spending |
| 4 | 45.2 | 26.3 | 20.9 | 23 | 🪙 Low Income – Low Spending |
| 3 | 41.1 | 88.2 | 17.1 | 35 | 🚀 High Income – Low Spending |

---

# Task 4 – Agglomerative Hierarchical Clustering

### 🎯 Objective
Build a cluster hierarchy bottom-up with Ward linkage and compare it with K-Means.

### 4.1 Dendrogram
```python
linked = linkage(df_2f, method="ward")

plt.figure(figsize=(15, 7))
dendrogram(linked)
plt.axhline(y=10, color="red", linestyle="--")
plt.show()
```
![Dendrogram](images/09_dendrogram.png)

**Explanation:** The dendrogram shows how customers merge step by step. Cutting at the red line reveals the natural number of clusters (**5**).

### 4.2 Fit the model
```python
agg = AgglomerativeClustering(n_clusters=5, linkage="ward")
df["Hier_Cluster"] = agg.fit_predict(df_2f)
```

### 4.3 – 4.5 Visualise, compare and profile
![Hierarchical clusters](images/10_hierarchical_clusters.png)
![K-Means vs Hierarchical](images/11_kmeans_vs_hierarchical.png)

| Cluster | Avg Age | Avg Income (k$) | Avg Spending Score | Customers |
|:---:|:---:|:---:|:---:|:---:|
| 0 | 41.0 | 89.4 | 15.6 | 32 |
| 1 | 32.7 | 86.5 | 82.1 | 39 |
| 2 | 42.5 | 55.8 | 49.1 | 85 |
| 3 | 25.3 | 25.1 | 80.1 | 21 |
| 4 | 45.2 | 26.3 | 20.9 | 23 |

**Explanation:** Hierarchical clustering recovers almost the same five segments as K-Means, with only small differences in cluster sizes. This agreement between two different methods increases confidence in the segmentation.

---

# Task 5 – DBSCAN Clustering

### 🎯 Objective
Use a density-based method that needs no pre-set K, can find irregular shapes, and flags outliers as noise.

### 5.1 Estimate epsilon with a k-distance plot
```python
neighbors = NearestNeighbors(n_neighbors=4).fit(df_2f)
distances, _ = neighbors.kneighbors(df_2f)
k_distances = np.sort(distances[:, -1])

plt.plot(k_distances)
plt.title("4-NN Distance Plot - Estimating DBSCAN Epsilon")
plt.show()
```
![k-distance](images/12_knn_distance_plot.png)

**Explanation:** The point where the sorted k-distance curve bends sharply upward suggests a good `eps` value.

### 5.2 Grid search over `eps` and `min_samples`
```python
eps_values = [0.2, 0.3, 0.4, 0.5, 0.6]
min_samples_values = [3, 4, 5, 6]

for eps in eps_values:
    for min_samples in min_samples_values:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(df_2f)
        # record clusters, noise points, silhouette (noise excluded)
```
**Explanation:** Every combination is scored by silhouette (computed **excluding noise points**), along with the number of clusters and noise points.

### 5.3 Final model
```python
dbscan_final = DBSCAN(eps=0.2, min_samples=4)
df["DBSCAN_Cluster"] = dbscan_final.fit_predict(df_2f)
```
**Best parameters:** `eps = 0.2`, `min_samples = 4`

| Label | Customers |
|:---:|:---:|
| −1 (Noise) | 73 |
| 0 | 7 |
| 1 | 79 |
| 2 | 21 |
| 3 | 14 |
| 4 | 6 |

![DBSCAN](images/13_dbscan_clusters.png)

---

# Task 6 – Algorithm Comparison & Business Insights

### 🎯 Objective
Compare all three algorithms side by side and turn the best segmentation into recommendations for mall management.

### 6.1 Three-panel comparison
![Comparison](images/14_algorithm_comparison.png)

### 6.2 Metrics summary
| Algorithm | Clusters | Silhouette Score |
|---|:---:|:---:|
| K-Means | 5 | 0.555 |
| Hierarchical (Ward) | 5 | 0.554 |
| DBSCAN | 5 | **0.617** |

> ⚠️ **Note:** DBSCAN's higher score is computed **after removing 73 noise points (36.5 % of customers)**, so it is not a like-for-like comparison with K-Means and Hierarchical, which assign every customer to a segment.

### 6.3 Business insights

| Segment | Profile | Recommended action |
|---|---|---|
| 💎 **High Income – High Spending** | Valuable, active buyers | Loyalty rewards, exclusive discounts, membership benefits |
| 🚀 **High Income – Low Spending** | Purchasing power, low engagement | Personalised recommendations, premium shopping offers |
| 🎯 **Low Income – High Spending** | Enthusiastic spenders, younger | Affordable bundles, special promotions |
| 🪙 **Low Income – Low Spending** | Price-sensitive | Budget-friendly promotions, seasonal discounts |
| ⚖️ **Medium Income – Medium Spending** | Largest group (81 customers) | Regular offers, reward points, festival promotions |

**Algorithm recommendation:** **K-Means** is recommended for this use case because it gives easy-to-interpret segments that cover every customer and are simple to use in campaigns. Hierarchical clustering is useful to understand relationships between groups, and DBSCAN is useful for detecting unusual customers and non-spherical groups.

---

## 🏆 Key Results

- ✅ **5 customer segments** found consistently by K-Means and Hierarchical clustering
- ✅ Best K confirmed by both **Elbow method** and **Silhouette score (0.555 at K = 5)**
- ✅ **DBSCAN** gives the highest silhouette (0.617) but labels 73 customers as noise
- ✅ **K-Means** recommended for practical, full-coverage marketing segmentation
- ✅ Each segment mapped to a specific **marketing strategy**

---

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/mall-customer-segmentation.git
cd mall-customer-segmentation

# 2. (Optional) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter

# 4. Launch the notebook
jupyter notebook main.ipynb
```

Run all cells from top to bottom (**Kernel → Restart & Run All**). Keep `Mall_Customers.csv` in the same folder as the notebook.

---

## 🔭 Limitations & Future Work

- Clustering uses only **two features**; adding Age (and Gender) could reveal richer segments
- The dataset is small (**200 customers**), so results may not generalise
- Try **Gaussian Mixture Models** or **K-Medoids** for comparison
- Add other validity metrics such as **Davies–Bouldin** and **Calinski–Harabasz**
- Build a **Power BI / Streamlit dashboard** for interactive segment exploration

---

## 👤 Author

**Darshil Kotadiya**
Diploma in Computer Engineering | AI, Machine Learning & Data Science

📧 kotadiyadarshil03@gmail.com
🔗 [LinkedIn](https://www.linkedin.com/in/darshil-kotadiya-154b15418)

---

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
