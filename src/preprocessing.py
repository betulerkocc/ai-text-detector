import re
import nltk
from nltk.corpus import stopwords

# NLTK paketlerini dosya yüklenirken güvenli bir şekilde indiriyoruz
try:
    nltk.download('stopwords', quiet=True)
except Exception as e:
    print(f"NLTK indirme uyarısı (İnternet bağlantınızı kontrol edin): {e}")

class TextPreprocessor:
    """
    Metin verilerini analiz öncesi temizlemek ve standartlaştırmak 
    için tasarlanmış optimize edilmiş veri ön işleme sınıfı.
    """
    
    def __init__(self, language: str = 'english'):
        """
        Gerekli dil paketlerini ve O(1) arama hızına sahip stopword kümesini tanımlar.
        """
        try:
            self.stop_words = set(stopwords.words(language))
        except LookupError:
            # Eğer üstteki indirme başarısız olduysa yedek bir mekanizma çalıştırır
            print("Stopwords bulunamadı, manuel yükleme deneniyor...")
            nltk.download('stopwords')
            self.stop_words = set(stopwords.words(language))

    def clean(self, text: str) -> str:
        """
        Metin üzerinde sırasıyla küçük harfe çevirme, noktalama temizliği 
        ve stopwords ayıklama işlemlerini yürütür.
        
        Zaman Karmaşıklığı (Time Complexity): O(W) -> W: Metindeki kelime sayısıdır.
        Girdi: Ham metin string yapısı
        Çıktı: Temizlenmiş ve tokenize edilmeye hazır string yapısı
        """
        if not isinstance(text, str):
            return ""

        # 1. Küçük harfe dönüştürme (Standartlaştırma)
        text = text.lower()

        # 2. Sayıları ve noktalama işaretlerini regex kullanarak hızlıca temizleme
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # 3. Kelimeleri ayırma (Tokenization) ve Gereksiz Kelimeleri (Stopwords) Filtreleme
        words = text.split()
        cleaned_words = [word for word in words if word not in self.stop_words]

        # 4. Temizlenmiş kelimeleri tek bir metin olarak birleştirme
        return " ".join(cleaned_words)