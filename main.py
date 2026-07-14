import pandas as pd
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.max_colwidth', None)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import datetime as dt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA

# ==========================================
# 1. VERİ YÜKLEME VE TEMİZLİK
# ==========================================
try:
    # Veri setini yükleme
    df = pd.read_csv(r'D:\Users\sedan\Downloads\archive (1)\DataCoSupplyChainDataset.csv', encoding='ISO-8859-1')
    print("✅ Veri seti başarıyla yüklendi.")
except FileNotFoundError:
    print("❌ Hata: Dosya bulunamadı! Lütfen CSV dosyasının adını kontrol edin.")
    exit()

# Sütun isimlerindeki boşlukları temizle
df.columns = [col.replace(' ', '_') for col in df.columns]

# Eksik verileri temizle (Kritik alanlar boşsa satırı sil)
df = df.dropna(subset=['Customer_Id', 'Order_Item_Total', 'Days_for_shipping_(real)'])

# ==========================================
# 2. ÖZELLİK MÜHENDİSLİĞİ (RFM + LOJİSTİK)
# ==========================================
# Tarih dönüşümü
df['order_date_(DateOrders)'] = pd.to_datetime(df['order_date_(DateOrders)'])
snapshot_date = df['order_date_(DateOrders)'].max() + dt.timedelta(days=1)

# Müşteri bazında gruplama (Recency, Frequency, Monetary, Shipping Metrics)
customer_df = df.groupby('Customer_Id').agg({
    'order_date_(DateOrders)': lambda x: (snapshot_date - x.max()).days, # Recency
    'Order_Item_Total': ['count', 'sum'], # Frequency, Monetary
    'Days_for_shipping_(real)': 'mean',   # Gerçek lojistik süresi
    'Days_for_shipment_(scheduled)': 'mean' # Planlanan lojistik süresi
})

# Sütun isimlerini düzenle
customer_df.columns = ['Recency', 'Frequency', 'Monetary', 'Avg_Real_Shipping', 'Avg_Scheduled_Shipping']

# Kritik Lojistik Metriği: Shipping Delay (Gecikme Skoru)
customer_df['Shipping_Delay'] = customer_df['Avg_Real_Shipping'] - customer_df['Avg_Scheduled_Shipping']
customer_df = customer_df.reset_index()

# ==========================================
# 3. ÖN İŞLEME (AYKIRI DEĞER VE ÖLÇEKLENDİRME)
# ==========================================
# Aykırı Değer Temizliği (IQR Yöntemi - Veriyi stabilize eder)
def remove_outliers(df, col):
    Q1 = df[col].quantile(0.05)
    Q3 = df[col].quantile(0.95)
    IQR = Q3 - Q1
    return df[(df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)]

cols_to_fix = ['Monetary', 'Frequency', 'Recency']
for col in cols_to_fix:
    customer_df = remove_outliers(customer_df, col)

features = ['Recency', 'Frequency', 'Monetary', 'Shipping_Delay']
X = customer_df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"✅ Ön işleme tamamlandı. Kalan müşteri sayısı: {len(customer_df)}")

# ==========================================
# 4. OPTİMUM KÜME SAYISI (ELBOW METHOD)
# ==========================================
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(range(1, 11), wcss, marker='o', color='navy')
plt.title('')
plt.xlabel('Küme Sayısı')
plt.ylabel('WCSS')
plt.grid(True)
plt.show()

# ==========================================
# 5. K-MEANS MODELLEME VE GÜVEN METRİKLERİ
# ==========================================
k_final = 4 # Grafiğe göre 4 idealdir, gerekirse değiştirilebilir
kmeans = KMeans(n_clusters=k_final, init='k-means++', random_state=42, n_init=10)
customer_df['Segment'] = kmeans.fit_predict(X_scaled)

# Güven Değerlerini Hesapla
sil_score = silhouette_score(X_scaled, customer_df['Segment'])
db_index = davies_bouldin_score(X_scaled, customer_df['Segment'])
ch_index = calinski_harabasz_score(X_scaled, customer_df['Segment'])

print("\n📊 --- MODEL GÜVEN (VALIDATION) DEĞERLERİ ---")
print(f"1. Silhouette Score (Netlik): {sil_score:.4f}  ")
print(f"2. Davies-Bouldin Index (Ayrışma): {db_index:.4f} ")
print(f"3. Calinski-Harabasz Index: {ch_index:.4f} ")

# ==========================================
# 6. KARŞILAŞTIRMALI ANALİZ (HIERARCHICAL CLUSTERING)
# ==========================================
hc = AgglomerativeClustering(n_clusters=k_final)
hc_labels = hc.fit_predict(X_scaled)
hc_sil = silhouette_score(X_scaled, hc_labels)
print(f"\n🔬 Karşılaştırma: Hierarchical Clustering Silhouette Skoru: {hc_sil:.4f}")

# ==========================================
# 7. PCA VE GÖRSELLEŞTİRME
# ==========================================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
customer_df['PCA1'] = X_pca[:, 0]
customer_df['PCA2'] = X_pca[:, 1]

plt.figure(figsize=(10, 6))
sns.scatterplot(x='PCA1', y='PCA2', hue='Segment', data=customer_df, palette='viridis', s=50, alpha=0.7)
plt.title('')
plt.legend(title='Segmentler')
plt.show()

# ==========================================
print("\n📝 --- SEGMENT BAZLI İSTATİSTİKLER ---")


summary_mean = customer_df.groupby('Segment')[features].mean().round(2)

segment_counts = customer_df.groupby('Segment')['Customer_Id'].count()

segment_percent = (segment_counts / segment_counts.sum() * 100).round(2)

summary_final = summary_mean.copy()
summary_final['Müşteri Sayısı'] = segment_counts
summary_final['Müşteri Yüzdesi (%)'] = segment_percent

summary_final = summary_final.sort_index()

print(summary_final)

customer_df.to_csv(
    'finalcik.csv',
    index=False,
    encoding='utf-8-sig'
)
