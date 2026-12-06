# Mall Customer Segmentation

## Deskripsi Proyek

Proyek ini merupakan implementasi deployment dari analisis
segmentasi pelanggan mal menggunakan algoritma K-Means.

Dashboard dibuat menggunakan Streamlit untuk menampilkan
karakteristik pelanggan berdasarkan usia, pendapatan tahunan,
dan Spending Score.

## Tujuan Proyek

1. Mengelompokkan pelanggan berdasarkan karakteristik yang tersedia.
2. Memahami perbedaan karakteristik setiap kelompok pelanggan.
3. Menyajikan hasil analisis dalam dashboard interaktif.
4. Mengintegrasikan model K-Means ke dalam aplikasi Streamlit.

## Dataset

Dataset Mall Customers terdiri dari 200 data pelanggan
dengan lima variabel:

- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

## Metode

Algoritma yang digunakan adalah K-Means dengan jumlah cluster
sebanyak 6 (K=6).

Fitur yang digunakan dalam pemodelan:

- Age
- Annual Income (k$)
- Spending Score (1-100)

Data dinormalisasi menggunakan MinMaxScaler sebelum
dikelompokkan menggunakan K-Means.

## Dashboard

Dashboard menampilkan empat pilar visualisasi:

1. Distribusi karakteristik pelanggan.
2. Komposisi gender pelanggan.
3. Hubungan antarvariabel.
4. Perbandingan karakteristik setiap cluster.

Dashboard juga menyediakan fitur untuk mencoba
prediksi cluster pelanggan baru.

## Teknologi

- Python
- Pandas
- Scikit-learn
- Plotly
- Streamlit
- Joblib

## Cara Menjalankan

Instal library:

pip install -r requirements.txt

Jalankan aplikasi:

streamlit run app.py

## Batasan Analisis

Spending Score merupakan skor yang tersedia dalam dataset,
bukan nominal transaksi aktual.

Dataset tidak menyediakan informasi frekuensi pembelian,
margin keuntungan, maupun Customer Lifetime Value.
Oleh karena itu, hasil segmentasi tidak dapat digunakan
untuk menyimpulkan profitabilitas pelanggan secara langsung.