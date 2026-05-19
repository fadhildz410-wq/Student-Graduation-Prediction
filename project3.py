# Instal Library
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Baca dataset 
df = pd.read_csv("../data/student_graduation.csv")
print(df.head())

# Visualisasi Data
plt.scatter(df["jam_belajar"], df["nilai_quiz"])
plt.xlabel("Jam Belajar")
plt.ylabel("Nilai Quiz")
plt.title("Hubungan Jam Belajar dengan Nilai Quiz")

plt.show()

x = df[[
    "jam_belajar",
    "kehadiran",
    "tugas_selesai",
    "nilai_quiz"
]]

y = df["lulus"]

# Split data 
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size = 0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(x_train, y_train)

# Lihat nilai x_test dan y_test
print("Data Uji (x_test):")
print(x_test)
print("\nData Uji (y_test):")
print(y_test)

# Prediksi
prediksi = model.predict(x_test)
print("Prediksi:", prediksi)

# Evaluasi
akurasi = accuracy_score(y_test, prediksi)
print("Akurasi:", akurasi*100, "%")

data_baru = [
    [5, 90, 8, 85],
    [6, 95, 9, 90],
    [2, 70, 5, 60],
    [3, 80, 6, 75]
]
hasil = model.predict(data_baru)
for i, pred in enumerate(hasil):
    status = "Lulus" if pred == 1 else "Tidak Lulus"
    print(f"Data {i+1}: {status}")

# Save model
import pickle
with open("../model/graduation_model.pkl", "wb") as file:
    pickle.dump(model, file)