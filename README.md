# Logistics-Oriented-Customer-Segmentation-Thesis-

This project focuses on advanced customer segmentation by integrating traditional RFM (Recency, Frequency, Monetary) metrics with Logistics Performance (Shipping Delays). Using the DataCo Supply Chain dataset, I developed a machine learning pipeline to identify high-value customers and detect potential churn risks caused by logistics inefficiencies.
🚀 Key Features & Workflow
Data Preprocessing:
Handled encoding issues and cleaned inconsistent column naming.
Managed missing values in critical fields (Customer ID, Sales, Shipping days).
Feature Engineering:
Engineered RFM metrics from raw transaction dates and sales.
Calculated a custom Shipping_Delay metric: Actual Shipping Days - Scheduled Shipping Days.
Outlier Management:
Applied the IQR (Interquartile Range) Method to stabilize the dataset and improve clustering accuracy.
Advanced Clustering:
Used the Elbow Method to determine the optimal number of clusters (k=4).
Implemented K-Means++ for robust centroid initialization.
Model Validation:
Evaluated model quality using Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index.
Performed cross-algorithm comparison with Agglomerative (Hierarchical) Clustering.
Dimensionality Reduction & Visualization:
Applied PCA (Principal Component Analysis) to reduce features to 2D for visual verification of cluster separation.
🛠 Tech Stack
Language: Python
Libraries: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
Algorithms: K-Means, Hierarchical Clustering (Agglomerative), PCA
📊 Evaluation Results
The model performance is measured by the following metrics (example values, update with your run results):
Silhouette Score: Measures cluster cohesion and separation.
Davies-Bouldin Index: Lower values indicate better-defined clusters.
PCA Visualization: Confirms that the segments are distinct and not overlapping.
💡 Business Insights (The "So What?")
Based on the 4 segments identified:
Segment 0 (Champions): High spending, frequent orders, low shipping delays. Strategy: Loyalty programs.
Segment 1 (At-Risk / Logistic Impacted): High-value customers experiencing significant shipping delays. Strategy: Immediate focus on logistics optimization to prevent churn.
Segment 2 (New/Occasional): Low frequency but recent purchases. Strategy: Retention-focused marketing.
Segment 3 (Hibernating): High recency (haven't shopped in a long time) and low frequency. Strategy: Re-engagement campaigns.
📂 Project Structure
code
Text
├── DataCoSupplyChainDataset.csv  # Raw Dataset
├── segmentation_analysis.py      # Main Python Script
├── finalcik.csv                  # Exported results with cluster labels
└── README.md                     # Documentation
⚙️ How to Run
Clone the repository.
Ensure you have the libraries installed: pip install pandas numpy scikit-learn matplotlib seaborn
Update the data path in the script.
Run the script: python segmentation_analysis.py
