# 🧠 Derin Öğrenme & Makine Öğrenmesi Rehberi (Deep Learning & PyTorch)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-F7931E?style=for-the-badge&logo=scikit-learn)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

Bu depo, **Makine Öğrenmesi (Machine Learning)** ve **Derin Öğrenme (Deep Learning)** süreçlerindeki temel teorik kavramları, matematiksel altyapıyı ve **PyTorch** ile **Scikit-Learn** kütüphaneleri kullanılarak gerçekleştirilen pratik uygulamaları içermektedir.

 projedeki çalışmalar, veri hazırlığından model yapısının mimarisine, eğitim süreçlerinden karar sınırlarının (decision boundaries) görsel analizine kadar uçtan uca rehber niteliğindedir.

---

## 📁 Proje Yapısı ve Dosyalar

```bash
.
├── 06-PytorchTrainingSteps.ipynb      # PyTorch ile model eğitimi adımları ve optimizasyon
├── 06-study_hours_grades.csv          # Çalışma saatleri ve not verisi (Regresyon)
├── 07-PyTorchTrainingStructural.ipynb  # Modüler PyTorch nn.Module mimarisi ve custom training loop
├── 08-LinearVsNonLinear.ipynb        # 🌟 Öne Çıkan Rehber: Doğrusal vs Doğrusal Olmayan Modellleme
├── 08-email_classification_svm.csv    # E-posta sınıflandırma verisi (Doğrusal Ayrılabilir)
├── 08-seismic_activity_svm.csv        # Sismik aktivite verisi (Doğrusal Ayrılamayan)
├── requirements.txt                   # Proje bağımlılıkları
└── README.md                          # Detaylı proje dokümantasyonu
```

---

## 🌟 Öne Çıkan Çalışma: `08-LinearVsNonLinear.ipynb`

`08-LinearVsNonLinear.ipynb` çalışması, makine öğrenmesi ve yapay sinir ağlarında en kritik konulardan biri olan **Doğrusal Ayrılabilirlik (Linear Separability)** ve **Aktivasyon Fonksiyonlarının (ReLU, Sigmoid vb.) Rolünü** iki farklı gerçek dünya senaryosu üzerinden incelemektedir.

### 🎯 Proje Senaryoları ve Veri Kümeleri

1. **E-Posta Sınıflandırması (`08-email_classification_svm.csv`):**
   - **Özellikler:** `subject_formality_score` (Konu resmilik skoru), `sender_relationship_score` (Gönderici ilişki skoru)
   - **Hedef:** `email_type` (0: Normal E-posta, 1: Spam)
   - **Karakteristik:** Veri noktaları 2B uzayda **düz bir çizgi (hiperdüzlem)** ile neredeyse kusursuz ayrılabilmektedir (**Doğrusal Ayrılabilir**).

2. **Sismik Aktivite Tespiti (`08-seismic_activity_svm.csv`):**
   - **Özellikler:** `underground_wave_energy` (Yeraltı dalga enerjisi), `vibration_axis_variation` (Titreşim ekseni değişimi)
   - **Hedef:** `seismic_event_detected` (0: Normal Aktivite, 1: Sismik Olay)
   - **Karakteristik:** Veri noktaları dairesel/halka şeklinde iç içe geçmiş bir dağılıma sahiptir ve düz bir doğru ile ayrılamaz (**Doğrusal Ayrılamayan / Non-Linear**).

---

### 📊 Model Karşılaştırması ve Başarım Tablosu

Notebook içerisinde 4 farklı model mimarisi eğitilmiş ve karar sınırları (decision boundaries) görselleştirilmiştir:

| Veri Kümesi | Problem Türü | Kullanılan Model | Model Tipi | Başarım (Accuracy) | Karar Sınırı Özelliği |
|---|---|---|---|:---:|---|
| **E-Posta Sınıflandırma** | Doğrusal Ayrılabilir | **Linear SVM** | Doğrusal | **%99.40** | Düz Çizgi (Lineer Hiperdüzlem) |
| **E-Posta Sınıflandırma** | Doğrusal Ayrılabilir | **PyTorch Single-Layer** | Doğrusal | **%99.40** | Düz Çizgi (Lineer Perceptron) |
| **Sismik Aktivite** | Doğrusal Ayrılamayan | **Linear SVM** | Doğrusal | **%50.00** | ❌ **Başarısız (Rastgele Tahmin)** |
| **Sismik Aktivite** | Doğrusal Ayrılamayan | **RBF Kernel SVM** | Doğrusal Olmayan | **%100.00** | ✅ Dairesel/Eğrisel Sınır (Kernel Trick) |
| **Sismik Aktivite** | Doğrusal Ayrılamayan | **PyTorch MLP (ReLU)** | Doğrusal Olmayan | **%100.00** | ✅ Karmaşık Eğrisel Yüzey (Neural Network) |

---

### 💡 Temel Çıkarımlar ve Teorik Notlar

1. **Doğrusal Modellerin Tıkanması (Linear Bottleneck):**
   - Veri kümesi doğrusal ayrılamıyorsa (örneğin dairesel XOR veya halka desenleri), `Linear SVM` veya aktivasyon fonksiyonsuz sinir ağları %50 rastgele tahmin seviyesine takılır.
2. **Aktivasyon Fonksiyonlarının Hayati Önemi:**
   - Derin öğrenmede katmanlar arasına `ReLU`, `Sigmoid`, `Tanh` gibi doğrusal olmayan (non-linear) aktivasyon fonksiyonları konulmazsa, 100 katmanlı bir yapay sinir ağı bile matematiksel matris çarpımları sonucunda **tek bir doğrusal katmana (Linear Layer)** indirgenir.
3. **RBF Kernel vs. PyTorch MLP:**
   - SVM, **Kernel Trick** kullanarak veriyi sonsuz/yüksek boyutlu uzaya haritalandırarak çözer.
   - PyTorch Çok Katmanlı Algılayıcı (MLP) ise ağırlık matrisleri ve aktivasyon fonksiyonları yardımıyla bu dönüştürmeyi temsil öğrenimi (representation learning) ile otomatik öğrenir.

---

## 🚀 Kurulum ve Çalıştırma

Projeyi yerel bilgisayarınızda çalıştırmak için aşağıdaki adımları takip edebilirsiniz:

### 1. Depoyu Klonlayın
```bash
git clone https://github.com/52BaranHaydar/Derin-Ogrenme.git
cd Derin-Ogrenme
```

### 2. Sanal Ortam (Virtual Environment) Oluşturun ve Aktifleştirin
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Bağımlılıkları Yükleyin
```bash
pip install -r requirements.txt
```

### 4. Jupyter Notebook'u Başlatın
```bash
jupyter notebook
```
Veya tercih ettiğiniz IDE (VS Code, PyCharm vb.) üzerinde `08-LinearVsNonLinear.ipynb` dosyasını açıp hücreleri sırasıyla çalıştırabilirsiniz.

---

## 🛠️ Kullanılan Teknolojiler

- **[PyTorch](https://pytorch.org/):** Derin öğrenme modelleri ve tensör işlemleri
- **[Scikit-Learn](https://scikit-learn.org/):** Makine öğrenmesi modelleri (Linear SVM, RBF SVM) ve başarım metrikleri
- **[Pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/):** Veri analizi ve manipülasyonu
- **[Matplotlib](https://matplotlib.org/) & [Seaborn](https://seaborn.pydata.org/):** Karar sınırları ve veri görselleştirme

---

## 👤 Yazar

- **Baran Haydar** - GitHub: [@52BaranHaydar](https://github.com/52BaranHaydar)

---

## 📜 Lisans

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır. Eğitim ve geliştirme amaçlı özgürce kullanılabilir.
