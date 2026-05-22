import os
import pickle
import streamlit as st
import sys

# src klasöründeki kodlarımızı okuyabilmesi için sistem yolunu ayarlıyoruz
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from preprocessing import TextPreprocessor

# Sayfa Yapılandırması ve Şık Tasarım
st.set_page_config(
    page_title="Yapay Zeka Metin Dedektörü", 
    page_icon="🤖", 
    layout="centered"
)

# Model ve Vectorizer'ı Performans İçin Önbelleğe Alarak Yükleme
@st.cache_resource
def load_trained_assets():
    model_path = os.path.join("models", "model.pkl")
    vec_path = os.path.join("models", "vectorizer.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        return None, None
        
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(vec_path, 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

# Modelleri Yükle
model, vectorizer = load_trained_assets()
preprocessor = TextPreprocessor(language='english')

# Başlık Bölümü
st.title("🤖 AI vs. Human Metin Tespit Sistemi")
st.markdown(
    "Girilen makale, ödev veya haber metinlerini analiz ederek bir **insan** tarafından mı "
    "yoksa **Yapay Zeka (ChatGPT/Claude vb.)** tarafından mı yazıldığını tahmin eder."
)
st.write("---")

if model is None or vectorizer is None:
    st.error("❌ Eğitilmiş model dosyaları bulunamadı! Lütfen önce terminalden `python src/train.py` komutunu çalıştırın.")
else:
    # Fonksiyonel İsterler: Giriş Yöntemi Seçimi
    option = st.radio(
        "Metin Sağlama Yöntemi Seçin:", 
        ("Metin Alanına Yapıştır", "Dosya Yükle (.txt)")
    )
    
    user_input = ""
    
    if option == "Metin Alanına Yapıştır":
        user_input = st.text_area(
            "Analiz edilecek İngilizce metni buraya girin:", 
            height=200, 
            placeholder="Metni buraya yapıştırın..."
        )
    else:
        uploaded_file = st.file_uploader("Bir metin (.txt) dosyası seçin", type=["txt"])
        if uploaded_file is not None:
            user_input = uploaded_file.read().decode("utf-8")
            st.info("📂 Dosya başarıyla okundu.")

    # Analiz Butonu
    if st.button("Metni Analiz Et", use_container_width=True):
        if user_input.strip() == "":
            st.warning("⚠️ Lütfen analiz etmek için bir metin girin veya dosya yükleyin.")
        else:
            with st.spinner("🧠 Yapay zeka metin kalıplarını inceliyor..."):
                # 1. Ön İşleme (Hız optimize edilmiştir)
                cleaned_text = preprocessor.clean(user_input)
                
                # 2. Sayısallaştırma (TF-IDF)
                vec_text = vectorizer.transform([cleaned_text])
                
                # 3. Model Tahmini ve Güven Skoru (Olasılık)
                prediction = model.predict(vec_text)[0]
                probabilities = model.predict_proba(vec_text)[0]
                
                st.write("---")
                st.subheader("📊 Analiz Sonucu")
                
                # 3. Model Tahmini ve Güven Skoru (Olasılık)
                probabilities = model.predict_proba(vec_text)[0]
                ai_probability = probabilities[1] # Yapay zeka olma olasılığı

                st.write("---")
                st.subheader("📊 Analiz Sonucu")

                # Varsayılan %50 eşiği yerine %70 yapıyoruz. 
                # Model %70'ten fazla emin değilse metni İNSAN kabul edecek.
                if ai_probability > 0.70:
                    st.error("🚨 **BU METİN YAPAY ZEKA (AI) TARAFINDAN ÜRETİLMİŞTİR**")
                    confidence = ai_probability * 100
                    st.metric(label="Yapay Zeka Tarafından Üretilme İhtimali", value=f"%{confidence:.2f}")
                else:
                    st.success("✍️ **BU METİN BİR İNSAN TARAFINDAN YAZILMIŞTIR**")
                    confidence = (1 - ai_probability) * 100
                    st.metric(label="İnsan Yazımı Olma İhtimali", value=f"%{confidence:.2f}")