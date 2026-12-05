# 🛍️ Mall Customer Segmentation — Unsupervised Machine Learning

> Segmenting mall shoppers with **K-Means, Hierarchical (Agglomerative) Clustering and DBSCAN** to support targeted marketing for **Nexus Malls / Phoenix Marketcity**.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-clustering-orange)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

---

## 🎥 Project Video

**Video walkthrough:** [▶️ Watch the project video here](https://drive.google.com/file/d/1wTPCjSr7puWZoFRz6b1TC1Zchj2SyN8Y/view?usp=sharing)

---

## 📌 Table of Contents

1. [Objective](#-objective)
2. [Dataset](#-dataset)
3. [Project Structure](#-project-structure)
4. [Pipeline Overview](#-pipeline-overview)
5. [Setup & How to Run](#-setup--how-to-run)
6. [Step-by-Step Code Explanation](#-step-by-step-code-explanation)
7. [Final Results](#-final-results)
8. [Customer Segmentation Report](#customer-segmentation-report--nexus-malls--phoenix-marketcity)

---

## 🎯 Objective

Treating every mall visitor the same wastes marketing budget. The goal of this project is to **discover natural groups of shoppers** using only customer attributes (no labels), compare three clustering algorithms, and turn the clusters into **business-ready shopper personas** with retail strategies.

---

## 📂 Dataset

**File:** `Mall_Customers.csv` — 200 customers, 5 columns, no missing values.

| Column | Type | Description |
|---|---|---|
| `CustomerID` | int | Unique customer ID |
| `Gender` | text | Male / Female (112 F, 88 M) |
| `Age` | int | Customer age |
| `Annual Income (k$)` | int | Annual income in thousand dollars |
| `Spending Score (1-100)` | int | Score assigned by the mall based on spending behaviour |

---

## 🗂️ Project Structure

```
Mall-Customer-Segmentation/
│
├── main.ipynb            # Full analysis notebook
├── Mall_Customers.csv    # Dataset
└── README.md             # This file
```

---

## 🔄 Pipeline Overview

```mermaid
flowchart TD
    A[Load Mall_Customers.csv] --> B[Rename columns & check missing values]
    B --> C[EDA: univariate, bivariate, gender summary]
    C --> D[Feature engineering: Gender encoding, IncomeGroup, AgeGroup, SpendingCategory]
    D --> E1[Experiment A: 2D features - Income + Spending]
    D --> E2[Experiment B: 4D features - Age, Income, Spending, Gender]
    E1 --> F[StandardScaler]
    E2 --> F
    F --> G[K-Means: Elbow + Silhouette to choose K]
    F --> H[Hierarchical: Dendrogram + linkage comparison]
    F --> I[DBSCAN: k-NN plot + grid search]
    G --> J[Profile clusters & assign personas]
    H --> J
    I --> J
    J --> K[Compare with Silhouette, Davies-Bouldin, Calinski-Harabasz]
    K --> L[Stability check + Business recommendation]
```

**In short:** `Load → Clean → EDA → Feature Engineering → Scale → Cluster (3 algorithms) → Evaluate → Profile → Business Strategy`

---

## ⚙️ Setup & How to Run

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd Mall-Customer-Segmentation

# 2. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter

# 3. Launch the notebook
jupyter notebook main.ipynb
```

Run the cells from top to bottom (**Kernel → Restart & Run All**).

---

## 🧩 Step-by-Step Code Explanation

### Step 0 — Import Libraries

**Objective:** Load every library needed for data handling, plotting, scaling, clustering and evaluation.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score)
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from scipy.cluster.hierarchy import linkage, dendrogram
```

**Explanation**
- `numpy`, `pandas` → numerical work and tabular data.
- `matplotlib`, `seaborn` → visualisation.
- `StandardScaler` → puts all features on the same scale.
- `KMeans`, `AgglomerativeClustering`, `DBSCAN` → the three clustering algorithms.
- `silhouette_score`, `davies_bouldin_score`, `calinski_harabasz_score` → internal metrics to judge clustering quality without labels.
- `PCA` → compresses 4 features to 2 so they can be plotted.
- `NearestNeighbors` → used to pick DBSCAN's `eps`.
- `linkage`, `dendrogram` → build and draw the hierarchical tree.

---

### Step 1 — Load & Inspect the Data

**Objective:** Understand the structure, data types and quality of the dataset.

```python
df = pd.read_csv('Mall_Customers.csv')
df.info()
df.head(10)
```

**Explanation:** `read_csv` loads the file; `info()` shows 200 rows, 5 columns, all non-null; `head(10)` previews the first 10 customers.

**Rename columns (cleaner names, no spaces/brackets):**

```python
df.rename(columns={
    "Annual Income (k$)": "AnnualIncome",
    "Spending Score (1-100)": "SpendingScore"
}, inplace=True)
```

**Check missing values and gender split:**

```python
df.isnull().sum()               # 0 missing values in every column
df['Gender'].value_counts()     # Female 112, Male 88
```

**Result:** The data is clean — no imputation required.

---

### Step 2 — Univariate Analysis

**Objective:** Study the distribution of each variable on its own.

```python
plt.figure(figsize=(7,4))
sns.histplot(df["Age"], bins=20, kde=True)      # same pattern for AnnualIncome and SpendingScore
plt.title("Age Distribution"); plt.show()

sns.boxplot(y=df["Age"])                         # boxplots for outlier detection
sns.countplot(x=df["Gender"])                    # gender distribution
```

**Explanation**
- `histplot(..., kde=True)` shows the shape of the distribution with a smooth density curve.
- `boxplot` shows the median, spread and outliers.
- `countplot` shows how many customers are male vs female (56% F / 44% M).

**Findings**
- **Age:** right-skewed, most customers are young (concentrated around 30–35).
- **Annual Income:** right-skewed, with a small number of high earners.
- **Spending Score:** roughly symmetric, centred around 45–55.

---

### Step 3 — Bivariate Analysis

**Objective:** See how the variables relate to each other and whether natural groups are visible.

```python
sns.scatterplot(x=df["AnnualIncome"], y=df["SpendingScore"])
sns.scatterplot(x=df["Age"], y=df["SpendingScore"], hue=df["Gender"])
sns.scatterplot(x=df["Age"], y=df["AnnualIncome"], hue=df["Gender"])

corr = df.select_dtypes(include="number").corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
```

**Explanation**
- The **Income vs Spending Score** scatter plot is the most important plot — it shows visible blobs of customers, a strong sign that clustering will work.
- `hue="Gender"` colours the points by gender to check if gender separates customers.
- The correlation heatmap shows that no pair of features is strongly linear, which is why we use clustering instead of regression.

---

### Step 4 — Gender-Wise Summary

**Objective:** Compare the average behaviour of male and female customers.

```python
gender_mean = df.groupby("Gender")[["Age", "AnnualIncome", "SpendingScore"]].mean()
gender_mean.plot(kind="bar", figsize=(10,5))
```

| Gender | Age | Income | Spending Score |
|---|---|---|---|
| Female | 38.10 | 59.25 | 51.53 |
| Male | 39.81 | 62.23 | 48.51 |

**Insight:** Females are slightly younger, earn slightly less, but spend slightly more. The difference is small, so gender alone does not explain spending.

---

### Step 5 — Feature Engineering & Preprocessing

**Objective:** Convert text to numbers and create human-readable groups for analysis.

**5.1 Encode Gender (Female → 0, Male → 1):**

```python
df['Gender_enc'] = df['Gender'].map({"Female": 0, "Male": 1})
```
Clustering algorithms need numbers, not text.

**5.2 Engineer new features:**

```python
df["IncomeGroup"] = pd.qcut(df["AnnualIncome"], q=3, labels=["Low", "Medium", "High"])

df["AgeGroup"] = pd.cut(df["Age"], bins=[17, 25, 40, 55, float("inf")],
                        labels=["Young", "Adult", "Middle-Aged", "Senior"])

df["SpendingCategory"] = pd.cut(df["SpendingScore"], bins=[0, 33, 66, 100],
                                labels=["Low", "Medium", "High"])
```

**Explanation**
- `pd.qcut` splits income into 3 groups with (almost) equal customer counts (35% / 32% / 33%).
- `pd.cut` uses fixed boundaries, which is useful for meaningful age bands and score bands.
- These columns are used for **reporting only**, not as clustering inputs.

**5.3 Select the two feature sets:**

```python
X_2d = df[["AnnualIncome", "SpendingScore"]]                      # Experiment A
X_5d = df[["Age", "AnnualIncome", "SpendingScore", "Gender_enc"]] # Experiment B (4 features)
```

| Experiment | Features | Shape |
|---|---|---|
| A — 2D | Income, Spending Score | (200, 2) |
| B — Multi-dimensional | Age, Income, Spending Score, Gender | (200, 4) |

> ℹ️ The variable is named `X_5d` in the notebook, but it actually contains **4 features**. No fifth feature was used.

**5.4 Standardise the features:**

```python
scaler_2d = StandardScaler()
X_2d_scaled = scaler_2d.fit_transform(X_2d)

scaler_5d = StandardScaler()
X_5d_scaled = scaler_5d.fit_transform(X_5d)

print(X_2d_scaled.mean(axis=0), X_2d_scaled.std(axis=0))   # ≈ 0 and 1
```

**Why scale?** K-Means, Hierarchical and DBSCAN are all **distance-based**. Without scaling, a feature with a large range (income up to 137) would dominate one with a small range (gender 0/1). After scaling, every feature has **mean ≈ 0 and standard deviation = 1**.

---

### Step 6 — K-Means Clustering

#### 6.1 Choose K (Elbow + Silhouette)

**Objective:** Find the best number of clusters.

```python
inertia_2d, silhouette_2d = [], []

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_2d_scaled)
    inertia_2d.append(kmeans.inertia_)
    silhouette_2d.append(silhouette_score(X_2d_scaled, labels))
```

**Explanation**
- The loop trains K-Means for K = 2 … 10.
- **Inertia** = total squared distance of points to their centroid (lower = tighter). The **elbow** is where the drop slows down.
- **Silhouette Score** (−1 to 1) = how well-separated the clusters are (higher = better).
- `init="k-means++"` gives smart starting centroids; `n_init=10` repeats with 10 starts and keeps the best; `random_state=42` makes results reproducible.
- The same loop is repeated for the 4D matrix (`X_5d_scaled`).

```python
best_k_2d = list(range(2, 11))[silhouette_2d.index(max(silhouette_2d))]
```

| Experiment | Best K | Best Silhouette |
|---|---|---|
| 2D | **5** | **0.5547** |
| 4D | 10 | 0.4208 |

> ⚠️ For 4D, the silhouette keeps rising until K = 10 (the end of the tested range), which means there is no clear cluster structure in 4D — a hint that Age and Gender add noise rather than structure.

#### 6.2 Train the final models

```python
kmeans_2d = KMeans(n_clusters=best_k_2d, init="k-means++",
                   n_init=20, max_iter=500, random_state=42)
df["KMeans_Cluster"] = kmeans_2d.fit_predict(X_2d_scaled)
```

`n_init=20` and `max_iter=500` give a more thorough final fit. `fit_predict` trains the model and returns a cluster label (0–4) for each customer. The 4D model is trained the same way and stored in `KMeans_5D_Cluster`.

```python
score_2d = silhouette_score(X_2d_scaled, df["KMeans_Cluster"])      # 0.5547
score_5d = silhouette_score(X_5d_scaled, df["KMeans_5D_Cluster"])   # 0.4208
```

**Conclusion:** the **2D feature set produces better-separated clusters**, so it is used for the rest of the project.

#### 6.3 Visualise K-Means clusters

```python
sns.scatterplot(x=df["AnnualIncome"], y=df["SpendingScore"],
                hue=df["KMeans_Cluster"], palette="viridis", s=70)

centroids = scaler_2d.inverse_transform(kmeans_2d.cluster_centers_)
plt.scatter(centroids[:, 0], centroids[:, 1], marker="*", s=400,
            color="red", edgecolor="black", label="Centroids")
```

`inverse_transform` converts centroids from scaled units back to real income/score units so they sit correctly on the plot.

**PCA for the 4D model:**

```python
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_5d_scaled)
print(pca.explained_variance_ratio_)     # 33.7% + 26.2% = 59.9%
```

PCA squeezes 4 features into 2 axes so the 4D clusters can be plotted. Only **59.9%** of the variance is kept, so the 2D picture is an approximation.

#### 6.4 Profile the clusters

```python
cluster_profile = df.groupby("KMeans_Cluster").agg(
    {"Age": "mean", "AnnualIncome": "mean", "SpendingScore": "mean"}
).sort_values(by="SpendingScore", ascending=False).round(2)

gender_split = pd.crosstab(df["KMeans_Cluster"], df["Gender"], normalize="index") * 100
final_profile = cluster_profile.join(gender_split)
```

`groupby` computes the average profile of each cluster, `crosstab(normalize="index")` gives the gender percentage inside each cluster, and `join` merges both tables.

| Cluster | Customers | Avg Age | Avg Income (k$) | Avg Spending | Female % |
|---|---|---|---|---|---|
| 1 | 39 | 32.69 | 86.54 | 82.13 | 53.85 |
| 2 | 22 | 25.27 | 25.73 | 79.36 | 59.09 |
| 0 | 81 | 42.72 | 55.30 | 49.52 | 59.26 |
| 4 | 23 | 45.22 | 26.30 | 20.91 | 60.87 |
| 3 | 35 | 41.11 | 88.20 | 17.11 | 45.71 |

#### 6.5 Assign shopper personas

Personas must be assigned by **reading the cluster averages above**, not by cluster number:

```python
persona = {
    1: "Big Spenders",        # high income, high spending
    3: "Careful Spenders",    # high income, low spending
    2: "Young Aspirers",      # youngest, low income, high spending
    4: "Budget Shoppers",     # low income, low spending, oldest group
    0: "Mainstream Shoppers"  # medium income, medium spending (largest group)
}
df["Retail_Persona"] = df["KMeans_Cluster"].map(persona)
```

> ⚠️ **Important:** In the original notebook the dictionary mapped `0 → Big Spenders`, `1 → Careful Spenders`, `3 → Young Aspirers`, etc. Cluster 0 actually has *medium* income and spending, and cluster 1 is the real "Big Spenders" group, so that mapping did not match the cluster profiles. Use the corrected dictionary above (and apply the same logic to the Hierarchical and DBSCAN persona dictionaries).

---

### Step 7 — Agglomerative Hierarchical Clustering

#### 7.1 Dendrogram analysis

**Objective:** Decide the number of clusters by looking at the merge tree.

```python
linkage_matrix = linkage(X_2d_scaled, method="ward")

dendrogram(linkage_matrix)                                         # full tree
dendrogram(linkage_matrix, truncate_mode="lastp", p=20)            # cleaner, last 20 merges
```

**Explanation:** `linkage(..., "ward")` merges points step-by-step, always choosing the merge that increases within-cluster variance the least. The dendrogram shows these merges — tall vertical lines mean very different clusters are being joined.

**Automatic cut distance:**

```python
distances = linkage_matrix[:, 2]
gaps = np.diff(distances)
largest_gap_index = np.argmax(gaps)

lower_distance = distances[largest_gap_index]
upper_distance = distances[largest_gap_index + 1]
cut_distance = (lower_distance + upper_distance) / 2

n_clusters = X_2d_scaled.shape[0] - np.sum(distances <= cut_distance)
```

The cut is placed in the **largest gap** between two consecutive merge distances (4.35 → 9.45), at **6.9**, which gives **5 clusters** — matching the K-Means result. `plt.axhline(y=cut_distance)` draws this cut on the dendrogram.

#### 7.2 Train and compare linkage methods

```python
agg_ward     = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
agg_complete = AgglomerativeClustering(n_clusters=n_clusters, linkage="complete")
agg_average  = AgglomerativeClustering(n_clusters=n_clusters, linkage="average")
```

| Linkage | Silhouette |
|---|---|
| **Ward** | **0.5538** |
| Complete | 0.5531 |
| Average | 0.4794 |

```python
best_linkage = max(scores, key=scores.get)       # 'ward'
df["Agg_Cluster"] = AgglomerativeClustering(
    n_clusters=n_clusters, linkage=best_linkage).fit_predict(X_2d_scaled)
```

Ward linkage is selected because it has the highest silhouette score.

#### 7.3 Compare with K-Means

```python
pd.crosstab(df["KMeans_Cluster"], df["Agg_Cluster"])

from sklearn.metrics import adjusted_rand_score
ari_score = adjusted_rand_score(df["KMeans_Cluster"], df["Agg_Cluster"])   # 0.942
```

**Explanation:** Cluster numbers are arbitrary labels (K-Means "cluster 2" may be Hierarchical "cluster 3"), so the simple "same label" match of **31.5%** is misleading. The **Adjusted Rand Index (ARI = 0.942)** compares the *groupings* instead of the numbers — a value close to 1 means K-Means and Hierarchical found almost identical segments.

---

### Step 8 — DBSCAN Clustering

#### 8.1 Choose epsilon with a k-distance plot

```python
neighbors = NearestNeighbors(n_neighbors=4).fit(X_2d_scaled)
distances, indices = neighbors.kneighbors(X_2d_scaled)
k_distances = np.sort(distances[:, 3])        # distance to the 4th nearest neighbour

plt.plot(k_distances)
```

**Explanation:** For every point we find the distance to its 4th nearest neighbour and sort them. The "elbow" where the curve rises sharply separates dense regions from sparse ones — a good value of `eps`. The initial choice was `eps = 0.35`.

#### 8.2 First DBSCAN model

```python
dbscan = DBSCAN(eps=0.35, min_samples=4, metric="euclidean")
df["DBSCAN_Cluster"] = dbscan.fit_predict(X_2d_scaled)
```

`eps` is the neighbourhood radius and `min_samples` the minimum neighbours for a "core" point. Label `-1` means **noise**. This first run gave 7 clusters and 16 noise points (8%) — too fragmented.

#### 8.3 Hyper-parameter grid search

```python
eps_values = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
min_samples_values = [3, 4, 5, 7, 10]

for eps in eps_values:
    for min_samples in min_samples_values:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_2d_scaled)
        noise_percentage = np.sum(labels == -1) / len(labels) * 100
        n_clusters = len(set(labels) - {-1})
        score = np.nan
        if n_clusters >= 2 and noise_percentage < 30:
            non_noise = labels != -1
            score = silhouette_score(X_2d_scaled[non_noise], labels[non_noise])
```

**Explanation**
- All 30 combinations are tried.
- A combination is **valid only if it has ≥ 2 clusters and < 30% noise** (a model that labels most customers as noise, or finds one giant cluster, is useless).
- The silhouette is computed on non-noise points only.
- A heatmap (`sns.heatmap(results_df.pivot(...))`) shows which settings work.

**Best parameters:** `eps = 0.4`, `min_samples = 10` → 4 clusters, **51 noise points (25.5%)**, silhouette 0.5972.

#### 8.4 Visualise and profile

```python
normal_data = df[df["DBSCAN_Cluster"] != -1]
noise_data  = df[df["DBSCAN_Cluster"] == -1]

sns.scatterplot(data=normal_data, x="AnnualIncome", y="SpendingScore",
                hue="DBSCAN_Cluster", palette="Set1", s=80)
plt.scatter(noise_data["AnnualIncome"], noise_data["SpendingScore"],
            color="grey", marker="x", s=100, label="Noise (-1)")
```

Noise points are drawn separately as grey crosses, so outliers and border customers are clearly visible. Profiles are then computed on clusters only, and the noise group is profiled separately (avg age 37.5, income 58.3, spending 44.5 — i.e. customers sitting between the main groups).

---

### Step 9 — Compare All Algorithms

**Objective:** Compare K-Means, Hierarchical and DBSCAN with three internal metrics.

```python
kmeans_silhouette = silhouette_score(X_2d_scaled, kmeans_labels)
kmeans_db         = davies_bouldin_score(X_2d_scaled, kmeans_labels)
kmeans_ch         = calinski_harabasz_score(X_2d_scaled, kmeans_labels)
# same for Hierarchical; for DBSCAN, noise points (-1) are removed first
```

| Metric | Meaning | Better |
|---|---|---|
| Silhouette Score | cohesion vs separation | Higher |
| Davies-Bouldin Index | average similarity between clusters | Lower |
| Calinski-Harabasz Index | between-cluster vs within-cluster variance | Higher |

| Algorithm | Hyper-parameters | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz | Noise % |
|---|---|---|---|---|---|---|
| **K-Means** | k=5, k-means++ | 5 | 0.5547 | 0.5722 | 248.65 | 0 |
| Hierarchical | n_clusters=5, ward | 5 | 0.5538 | 0.5779 | 244.41 | 0 |
| DBSCAN | eps=0.4, min_samples=10 | 4 | 0.5972 | 0.4734 | 263.61 | 25.5 |

> ⚠️ **Fair-comparison note:** DBSCAN's numbers are the highest, but they are computed **after removing 25.5% of customers as noise**, so it is not a like-for-like comparison. K-Means and Hierarchical score every customer.
>
> 🛠️ **Small bug in the original notebook:** the "Final Hyperparameters" column printed `k=KMeans(...)` and `n_clusters=1`, because `kmeans_2d` was an object and the variable `n_clusters` was overwritten later by the DBSCAN loop. Use `f"k={best_k_2d}"` and store the hierarchical cluster count in its own variable (e.g. `n_clusters_agg = 5`).

---

### Step 10 — K-Means Stability Check

**Objective:** Make sure the result does not depend on a lucky random start.

```python
random_states = [0, 7, 21, 42, 99]
scores = []
for seed in random_states:
    km = KMeans(n_clusters=5, init="k-means++", n_init=20,
                max_iter=500, random_state=seed)
    scores.append(silhouette_score(X_2d_scaled, km.fit_predict(X_2d_scaled)))

print(f"{np.mean(scores):.4f} ± {np.std(scores):.4f}")      # 0.5547 ± 0.0000
```

**Explanation:** K-Means is retrained with 5 different seeds. The silhouette is identical every time (std = 0), proving the 5 segments are **stable and reproducible** on this dataset.

---

## 📊 Final Results

| Item | Result |
|---|---|
| Best feature set | 2D (Income + Spending Score) |
| Best K (K-Means) | 5 (silhouette 0.5547) |
| Hierarchical agreement with K-Means | ARI = 0.942 |
| DBSCAN | 4 clusters, 25.5% noise |
| Recommended algorithm | **K-Means (k = 5)** |
| Stability | 0.5547 ± 0.0000 over 5 seeds |

### Segments and recommended retail strategy

| Segment | Profile | Retail Strategy |
|---|---|---|
| **Big Spenders** | High income, high spending | Premium lounge, luxury pop-ups, exclusive events |
| **Careful Spenders** | High income, low spending | Personalised premium offers, previews, loyalty rewards |
| **Young Aspirers** | Youngest, low income, high spending | Student discounts, affordable fashion pop-ups, social-media campaigns |
| **Budget Shoppers** | Low income, low spending | Value stores near entrances, coupons in the mall app |
| **Mainstream Shoppers** | Medium income, medium spending (largest group, 81 customers) | General promotions, family offers, weekday loyalty benefits |

---

# Customer Segmentation Report – Nexus Malls / Phoenix Marketcity

## 1. Business Problem and Dataset

The main business problem was to identify different types of shoppers so that Nexus Malls / Phoenix Marketcity could improve customer engagement, marketing campaigns, and retail strategies. Treating every customer equally may not produce effective results because customers have different income levels, ages, and spending behaviours.

For this project, I used the **Mall Customers dataset**, containing 200 customer records with features such as Customer ID, Gender, Age, Annual Income (k$), and Spending Score (1–100). The objective was to discover natural customer groups using unsupervised machine learning.

## 2. Features Used for Clustering: 2D vs 4D

I used two feature sets for clustering:

- **2D Feature Set:** Annual Income (k$) and Spending Score (1–100). This combination was selected because it directly represents customers' purchasing capacity and spending behaviour. It also makes cluster visualization easier.
- **Multi-dimensional (4D) Feature Set:** Age, Gender (encoded numerically), Annual Income, and Spending Score. This provides a broader customer profile but makes visualization and interpretation more difficult. No fifth feature was used.

All numerical features were standardized before clustering so that differences in feature scales would not dominate the distance calculations.

The 2D set produced clearer clusters: K-Means reached a Silhouette Score of **0.5547** at K = 5, compared with **0.4208** for the 4D set, whose score kept rising up to K = 10 without a clear structure. The 2D feature set was therefore used for the final analysis.

## 3. Algorithm Performance

I evaluated three clustering algorithms: K-Means, Hierarchical Clustering, and DBSCAN. Their performance was compared using Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index.

| Algorithm | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz | Noise |
|---|---|---|---|---|---|
| K-Means | 5 | 0.5547 | 0.5722 | 248.65 | 0% |
| Hierarchical (Ward) | 5 | 0.5538 | 0.5779 | 244.41 | 0% |
| DBSCAN (eps 0.4, min_samples 10) | 4 | 0.5972 | 0.4734 | 263.61 | 25.5% |

The best-performing algorithm for this business problem was **K-Means (K = 5)**, with a Silhouette Score of **0.5547**, Davies-Bouldin Index of **0.5722**, and Calinski-Harabasz Index of **248.65**. These results indicate moderately well-separated and compact clusters. DBSCAN scored numerically higher, but only after excluding 25.5% of customers as noise, so it is not a fair like-for-like comparison. Hierarchical clustering gave almost the same result as K-Means (Adjusted Rand Index = 0.942), and K-Means was stable across five random seeds (0.5547 ± 0.0000).

The result **aligned** with business intuition because customers with similar income and spending patterns were grouped together, forming the five well-known income–spending groups. However, clustering results represent statistical patterns and should not automatically be treated as confirmed customer behaviour.

## 4. Customer Segments

The clustering analysis identified the following shopper personas:

- **Big Spenders (39 customers):** High annual income (~86.5k$) and high spending score (~82). They may respond well to premium shopping experiences and exclusive offers.
- **Careful Spenders (35 customers):** High income (~88.2k$) but low spending score (~17). Personalized promotions may encourage greater engagement.
- **Young Aspirers (22 customers):** The youngest group (average age ~25) with low income (~25.7k$) but high spending score (~79). They may be interested in fashion, entertainment, and lifestyle experiences.
- **Budget Shoppers (23 customers):** Low income (~26.3k$) and low spending score (~21), with the oldest average age (~45). Affordable products, value-based offers, and comfortable shopping experiences may appeal to this group.
- **Mainstream Shoppers (81 customers):** Medium income (~55.3k$) and medium spending score (~50), average age ~43. This is the largest group; general promotions and loyalty benefits suit them.

*Note: Segment names were matched to the actual K-Means cluster averages. A separate "Mature Savers" cluster did not emerge; the older, low-spending customers fall into the Budget Shoppers group.*

## 5. Future Improvements

The next step would be to collect additional behavioural data, including purchase categories, transaction history, visit frequency, preferred shopping times, and mall-app interactions. Semi-supervised learning could also be explored if reliable customer labels become available.

Finally, I would develop a real-time persona-tagging API connected to the mall's mobile application. It could update customer segments based on recent interactions and recommend relevant offers, events, and shopping experiences.

Overall, this project demonstrates how unsupervised learning can help malls understand customer groups and make more informed retail decisions.

---

## 👤 Author

**Darshil Kotadiya**
Diploma in Computer Engineering | AI, Machine Learning & Data Science
📧 kotadiyadarshil03@gmail.com
🔗 [LinkedIn](https://www.linkedin.com/in/darshil-kotadiya-154b15418)
