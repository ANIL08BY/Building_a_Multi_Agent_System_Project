# ⚖️ Building a Multi-Agent System: RLHF Comparative Preference & Reward Judge

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-building-a-multi-agent-system-project.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/Anl08By/Building_a_Multi_Agent_System_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Building_a_Multi_Agent_System_Project)

Bu proje, **RLHF Comparative Preference Dataset** üzerinde hiçbir harici **API Key** veya buluta yerel **ChromaDB** klasörü taşıma gereksinimi olmadan çalışan **4 Uzman Ajanlı (Bağlam/Hafıza Ajanı, Analitik Yanıt Ajanı A, Yapısal Uzman Ajan B ve Hibrit RLHF Ödül/Hakem Ajanı)** bir yapay zeka hizalama (alignment) ve değerlendirme platformudur.

---

## 🔗 Proje Bağlantıları

* **🚀 Streamlit Canlı Uygulama:** [https://anil-building-a-multi-agent-system-project.streamlit.app/](https://anil-building-a-multi-agent-system-project.streamlit.app/)
* **🤗 Hugging Face Model Deposu:** [https://huggingface.co/Anl08By/Building_a_Multi_Agent_System_Project/tree/main](https://huggingface.co/Anl08By/Building_a_Multi_Agent_System_Project/tree/main)
* **💻 GitHub Kaynak Kodu:** [https://github.com/ANIL08BY/Building_a_Multi_Agent_System_Project](https://github.com/ANIL08BY/Building_a_Multi_Agent_System_Project)
* **📊 Kaggle Veri Seti:** [RLHF Comparative Preference Dataset](https://www.kaggle.com/datasets/zusmani/rlhf-comparative-preference-dataset)

---

## 🧠 Mimari ve Öne Çıkan Teknik Özellikler

1. **Pozisyon Yanlılığı İçermeyen Karşılaştırmalı RLHF Şeması:**
   * Veri seti `kagglehub` ile doğrudan çekilmiş, bilgi taşımayan `ID` sütunları ayıklanmış ve kayıtlar `%50 Aday A - %50 Aday B` dengeli **`Prompt_Text`**, **`Response_A`**, **`Response_B`** ve **`Preference_Label`** yapısına standartlaştırılmıştır.
2. **RLHF Özellik Mühendisliği ve Alan Bilgisine Göre Outlier Baskılama:**
   * İstem karmaşıklığı (`Prompt_Words`), aday kelime/karakter hacimleri (`Words_A`, `Words_B`, `Chars_A`, `Chars_B`), net detay farkı (`Word_Diff_AB`), uzunluk oranı (`Length_Ratio_AB`), yapısal maddeleme/açıklama skorları (`Structure_Score_A`, `Structure_Diff_AB`) ve 4 kademeli **Hizalanma Katmanı (`Preference_Tier`: `Belirsiz_Fark`, `Dengeli_Tercih`, `Net_Ustunluk`, `Yuksek_Hizalanma`)** türetilmiştir.
   * Uzun yazılım kodu ve akademik açıklama içeren uzman yanıtlarını kaybetmemek için kutu grafiği (`boxplot`) analizi sonrasında **1.5 × IQR Baskılama (`clip`)** uygulanmıştır.
3. **Çizge Kuramı (`NetworkX`) ile İstem Konuları ve Hizalanma Ağı:**
   * Kullanıcı istemlerindeki baskın kavramlar ile RLHF hizalanma katmanları arasındaki ağırlıklı etkileşim çizgesi kurularak `PageRank` merkeziyet analizi gerçekleştirilmiştir.
4. **5 Farklı Ödül (Reward) Modeli ile Hibrit Hakemlik:**
   * `StandardScaler` sonrasında **`DecisionTreeClassifier`**, **`LogisticRegression`**, **`RandomForestClassifier`**, **`NLP_TFIDF_Pipeline`** ve `EarlyStopping` destekli **`ANN - Deep Learning` (`Sequential`: `32-16-8` `ReLU` + `Sigmoid`)** modelleri eğitilmiştir.
5. **Canlı Çoklu Ajan Arenası (Streamlit + Hugging Face Hub):**
   * Uygulama, modelleri doğrudan Hugging Face `saved_models_multi_agent/` alt klasöründen çeker; bellek içi TF-IDF RAG motoruyla insan onaylı referansları getirir ve iki aday yanıtı tüm ödül modelleriyle anlık puanlayarak kazanan ajanı seçer.

---

## 📂 Depo Yapısı ve Kaydedilen Modeller (`saved_models_multi_agent/`)

Hugging Face deposundaki `saved_models_multi_agent/` klasöründe yer alan üretim dosyaları:

* `decision_tree_reward.pkl` – Karar Ağacı RLHF ödül modeli
* `logistic_regression_reward.pkl` – Lojistik Regresyon ödül modeli
* `random_forest_reward.pkl` – Rastgele Orman topluluk ödül modeli
* `nlp_tfidf_reward_pipeline.pkl` – Metin tabanlı TF-IDF + Lojistik Regresyon ödül hattı
* `ann_reward_model.keras` – Eğitilmiş Keras Yapay Sinir Ağı ödül modeli
* `standard_scaler.pkl` & `label_encoder.pkl` – Ölçekleyici ve katman etiket kodlayıcısı
* `analytics_summary.pkl` – Hizalanma katmanları, model skorları ve `NetworkX` merkeziyet özetleri
* `multi_agent_blueprint.pkl` & `latest_multi_agent_report.pkl` – 4 ajanlı mimari özeti ve örnek değerlendirme raporu

---

## ⚙️ Yerel Kurulum ve Çalıştırma

```bash
git clone https://github.com/ANIL08BY/Building_a_Multi_Agent_System_Project.git
cd Building_a_Multi_Agent_System_Project
pip install -r requirements.txt
streamlit run app.py
```