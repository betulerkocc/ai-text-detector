import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Modüler mimari gereği ön işleme sınıfımızı çağırıyoruz
from preprocessing import TextPreprocessor

def train_model():
    """
    Kaggle veri setini yükler, sütun isimlerini otomatik normalize eder,
    veri boyutuna göre dinamik örneklem alır ve modelleri kaydeder.
    """
    print("Veri seti ile eğitim süreci başlatıldı...")
    
    data_path = os.path.join("data", "ai_vs_human.csv")
    model_dir = "models"
    
    if not os.path.exists(data_path):
        print(f"Hata: {data_path} bulunamadı! Lütfen csv dosyasını data/ klasörüne atın.")
        return

    # 1. Veriyi Yükleme
    print("Veri seti okunuyor...")
    df = pd.read_csv(data_path)
    
    # Sütun isimlerindeki olası büyük/küçük harf veya boşluk hatalarını temizliyoruz
    df.columns = df.columns.str.strip().str.lower()
    
    # Sütun adının 'generated' veya 'label' olma ihtimaline karşı kontrol sağlıyoruz
    target_col = None
    for col in ['generated', 'label']:
        if col in df.columns:
            target_col = col
            break
            
    if target_col is None:
        print(f"Hata: Veri setinde hedef sınıf sütunu bulunamadı! Mevcut sütunlar: {list(df.columns)}")
        return

    print(f"Hedef sütun tespit edildi: '{target_col}'")
    
    # Hata önleme mekanizması: Sınıf başına düşen minimum eleman sayısını buluyoruz
    min_class_size = df[target_col].value_counts().min()
    
    # Eğer veri setinde yeterli eleman varsa 10.000 örnek seç, yoksa eldeki verinin en dengeli halini kullan
    sample_size = min(10000, min_class_size)
    
    if sample_size > 1:
        df = df.groupby(target_col, group_keys=False).apply(lambda x: x.sample(sample_size, random_state=42))
        print(f"Eğitim ve test için optimize edilen veri boyutu: {len(df)} satır (Sınıf başına {sample_size} örnek).")
    else:
        print(f"Veri seti çok küçük ({len(df)} satır). Örnekleme yapılmadan doğrudan eğitiliyor.")

    # 2. Metin Ön İşleme (Preprocessing)
    preprocessor = TextPreprocessor(language='english')
    print("Metinler temizleniyor...")
    df['cleaned_text'] = df['text'].apply(preprocessor.clean)

    # 3. Train-Test Ayrımı
    # Eğer veri seti çok küçükse (örneğin 6 satır) bölme hatası vermemesi için test_size'ı dinamik yapıyoruz
    test_size = 0.2 if len(df) >= 10 else 0.01
    
    if test_size > 0.01:
        X_train, X_test, y_train, y_test = train_test_split(
            df['cleaned_text'], 
            df[target_col], 
            test_size=test_size, 
            random_state=42, 
            stratify=df[target_col]
        )
    else:
        X_train, X_test, y_train, y_test = df['cleaned_text'], df['cleaned_text'], df[target_col], df[target_col]

    # 4. Vektörizasyon (TF-IDF)
    print("TF-IDF Vektörleştirme yapılıyor...")
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=1 if len(df)<10 else 2)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 5. Model Eğitimi (Logistic Regression)
    print("Klasifikasyon modeli eğitiliyor...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vec, y_train)

    # 6. Performans Ölçümü
    predictions = model.predict(X_test_vec)
    print("\n================ MODEL TEST PERFORMANSI ================")
    print(f"Accuracy (Doğruluk Skoru): %{accuracy_score(y_test, predictions)*100:.2f}")
    print("\nSınıflandırma Raporu (Precision, Recall, F1-Score):")
    print(classification_report(y_test, predictions, target_names=["İnsan (Human)", "Yapay Zeka (AI)"], zero_division=0))
    print("=========================================================\n")

    # 7. Modelleri Kaydetme
    os.makedirs(model_dir, exist_ok=True)
    
    with open(os.path.join(model_dir, "model.pkl"), "wb") as f:
        pickle.dump(model, f)
        
    with open(os.path.join(model_dir, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
        
    print("Model ve vektörizer 'models/' klasörüne başarıyla kaydedildi!")

if __name__ == "__main__":
    train_model()