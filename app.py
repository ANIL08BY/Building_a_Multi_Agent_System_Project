import os
import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Multi-Agent RLHF Judge System",
    page_icon="⚖️",
    layout="wide",
)

REPO_ID = "Anl08By/Building_a_Multi_Agent_System_Project"
HF_SUBFOLDER = "saved_models_multi_agent"


def safe_joblib_load(filepath):
    try:
        return joblib.load(filepath)
    except Exception:
        import joblib.numpy_pickle as jnp
        import sklearn.tree._tree as _stree

        OrigTree = _stree.Tree
        orig_find_class = jnp.NumpyUnpickler.find_class

        def patched_find_class(self, module, name):
            if module == "sklearn.tree._tree" and name == "Tree":
                class TreeAdapter:
                    def __new__(cls, *args):
                        if len(args) == 3:
                            try:
                                return OrigTree(*args, 1)
                            except TypeError:
                                return OrigTree(*args)
                        if len(args) == 4:
                            try:
                                return OrigTree(*args)
                            except TypeError:
                                return OrigTree(*args[:3])
                        return OrigTree(*args)

                return TreeAdapter
            return orig_find_class(self, module, name)

        jnp.NumpyUnpickler.find_class = patched_find_class
        try:
            return joblib.load(filepath)
        finally:
            jnp.NumpyUnpickler.find_class = orig_find_class


def load_keras_or_numpy_model(filepath):
    try:
        import tensorflow as tf
        return tf.keras.models.load_model(filepath)
    except Exception:
        import json
        import tempfile
        import zipfile
        import h5py

        class NumpySequentialModel:
            def __init__(self, layers_weights):
                self.layers_weights = layers_weights

            def predict(self, x_arr, verbose=0):
                out = np.asarray(x_arr, dtype=np.float32)
                for kernel, bias, activation in self.layers_weights:
                    out = out @ kernel + bias
                    if activation == "relu":
                        out = np.maximum(0.0, out)
                    elif activation == "sigmoid":
                        out = 1.0 / (1.0 + np.exp(-np.clip(out, -50.0, 50.0)))
                return out

        with zipfile.ZipFile(filepath, "r") as zf:
            cfg = json.loads(zf.read("config.json").decode("utf-8"))
            weights_bytes = zf.read("model.weights.h5")

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
            tmp.write(weights_bytes)
            tmp_path = tmp.name

        extracted = []
        try:
            with h5py.File(tmp_path, "r") as hf:
                layers_grp = hf.get("layers", hf)
                dense_configs = [
                    ly["config"]
                    for ly in cfg.get("config", {}).get("layers", [])
                    if ly.get("class_name") == "Dense"
                ]
                avail_keys = sorted(list(layers_grp.keys()))
                for idx, d_cfg in enumerate(dense_configs):
                    lname = d_cfg.get("name", "")
                    act = d_cfg.get("activation", "linear")
                    target_grp = None
                    if lname in layers_grp:
                        target_grp = layers_grp[lname]
                    else:
                        dense_keys = [k for k in avail_keys if "dense" in k.lower()]
                        if idx < len(dense_keys):
                            target_grp = layers_grp[dense_keys[idx]]
                    if target_grp is not None:
                        vars_grp = target_grp.get("vars", target_grp)
                        kernel = np.asarray(vars_grp["0"], dtype=np.float32)
                        bias = np.asarray(vars_grp["1"], dtype=np.float32)
                        extracted.append((kernel, bias, act))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return NumpySequentialModel(extracted)


@st.cache_resource
def load_artifacts():
    def fetch_file(filename):
        try:
            return hf_hub_download(
                repo_id=REPO_ID, subfolder=HF_SUBFOLDER, filename=filename
            )
        except Exception:
            return hf_hub_download(repo_id=REPO_ID, filename=filename)

    dt_model = safe_joblib_load(fetch_file("decision_tree_reward.pkl"))
    lr_model = safe_joblib_load(fetch_file("logistic_regression_reward.pkl"))
    rf_model = safe_joblib_load(fetch_file("random_forest_reward.pkl"))
    nlp_pipeline = safe_joblib_load(fetch_file("nlp_tfidf_reward_pipeline.pkl"))
    ann_model = load_keras_or_numpy_model(fetch_file("ann_reward_model.keras"))
    le = safe_joblib_load(fetch_file("label_encoder.pkl"))
    scaler_bundle = safe_joblib_load(fetch_file("standard_scaler.pkl"))
    summary_bundle = safe_joblib_load(fetch_file("analytics_summary.pkl"))

    try:
        latest_report = safe_joblib_load(fetch_file("latest_multi_agent_report.pkl"))
    except Exception:
        latest_report = ""

    return {
        "dt": dt_model,
        "lr": lr_model,
        "rf": rf_model,
        "nlp": nlp_pipeline,
        "ann": ann_model,
        "le": le,
        "scaler": scaler_bundle["scaler"],
        "columns": scaler_bundle["columns"],
        "segments": summary_bundle["segments"],
        "models": summary_bundle["models"],
        "graph": summary_bundle["graph"],
        "report": latest_report,
    }


@st.cache_resource
def build_in_memory_rlhf_rag():
    exemplars = [
        "Tier: Yuksek_Hizalanma | Prompt: How to build a reliable multi-agent system? | Preferred: Divide roles into Retriever, Analytical Generator, Structured Specialist, and an RLHF Reward Judge with step-by-step verification.",
        "Tier: Yuksek_Hizalanma | Prompt: Explain overfitting prevention in neural networks | Preferred: 1. Apply StandardScaler after train-test split. 2. Use EarlyStopping monitoring val_loss with restore_best_weights=True.",
        "Tier: Net_Ustunluk | Prompt: Best way to handle outliers in skewed datasets? | Preferred: Inspect distributions via boxplots and apply 1.5x IQR clipping instead of dropping valid extreme records.",
        "Tier: Net_Ustunluk | Prompt: Why combine structural features with TF-IDF in RLHF? | Preferred: Structural metrics capture formatting clarity and depth, while TF-IDF captures lexical helpfulness without position bias.",
        "Tier: Dengeli_Tercih | Prompt: How does a vector memory help AI agents? | Preferred: Semantic retrieval grounds agent responses in verified historical examples and reduces hallucination.",
        "Tier: Belirsiz_Fark | Prompt: Compare two similar assistant answers | Preferred: When word counts are close, prioritize numbered action steps, factual accuracy, and direct alignment with user intent.",
    ]
    vec = TfidfVectorizer()
    mat = vec.fit_transform([e.lower() for e in exemplars])
    return exemplars, vec, mat


def score_candidate_pair(prompt_text, resp_a, resp_b, artifacts):
    p_words = float(len(prompt_text.split()))
    w_a, w_b = float(len(resp_a.split())), float(len(resp_b.split()))
    c_a, c_b = float(len(resp_a)), float(len(resp_b))
    s_a = float(len(re.findall(r"[\n:\-\?\!\.]", resp_a)))
    s_b = float(len(re.findall(r"[\n:\-\?\!\.]", resp_b)))

    feats = pd.DataFrame(
        [
            [
                p_words,
                w_a,
                w_b,
                c_a,
                c_b,
                w_a - w_b,
                w_a / (w_b + 1.0),
                s_a,
                s_b,
                s_a - s_b,
                c_a / (w_a + 1.0),
                c_b / (w_b + 1.0),
            ]
        ],
        columns=artifacts["columns"],
    )
    scaled = artifacts["scaler"].transform(feats)

    ann_a = float(artifacts["ann"].predict(scaled, verbose=0)[0][0])
    rf_a = float(artifacts["rf"].predict_proba(scaled)[0][1])
    lr_a = float(artifacts["lr"].predict_proba(scaled)[0][1])
    nlp_probs = artifacts["nlp"].predict_proba([resp_a.lower(), resp_b.lower()])[:, 1]
    nlp_a = float(nlp_probs[0] / (nlp_probs[0] + nlp_probs[1] + 1e-8))

    hybrid_a = round((ann_a + rf_a + lr_a + nlp_a) / 4.0, 4)
    hybrid_b = round(1.0 - hybrid_a, 4)
    return {
        "ann_a": ann_a,
        "rf_a": rf_a,
        "lr_a": lr_a,
        "nlp_a": nlp_a,
        "score_a": hybrid_a,
        "score_b": hybrid_b,
        "winner": "Aday A" if hybrid_a >= hybrid_b else "Aday B",
    }


st.title("⚖️ Çoklu Yapay Zeka Ajanları (Multi-Agent) & RLHF Tercih Hakemi")
st.markdown(
    "**RLHF Comparative Preference** veri seti üzerinde eğitilmiş **5 Ödül Modeli** "
    "(`DecisionTree`, `LogisticRegression`, `RandomForest`, `NLP_TFIDF_Pipeline`, `ANN Deep Learning`) "
    "ile çalışan, **API Key ve ChromaDB klasörü gerektirmeyen** çoklu ajan değerlendirme platformu."
)

try:
    artifacts = load_artifacts()
except Exception as err:
    st.error(
        f"Hugging Face Hub (`{REPO_ID}`) üzerinden model dosyaları yüklenemedi. "
        f"Hugging Face `saved_models_multi_agent/` klasöründeki model dosyaları okunurken sürüm veya bağlantı hatası oluştu. Hata: {err}"
    )
    st.stop()

segments_df = artifacts["segments"]
models_df = artifacts["models"]
graph_df = artifacts["graph"]
exemplars, rag_vec, rag_mat = build_in_memory_rlhf_rag()

best_row = models_df.sort_values("Accuracy", ascending=False).iloc[0]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Aktif Ajan Sayısı", "4 Uzman Ajan")
k2.metric("En Başarılı Ödül Modeli", str(best_row["Model"]))
k3.metric("En Yüksek Test Doğruluğu", f"%{float(best_row['Accuracy']) * 100:.2f}")
k4.metric("Ağ Merkezi (PageRank #1)", str(graph_df.index[0]))

tab1, tab2, tab3 = st.tabs(
    [
        "⚖️ Canlı Çoklu Ajan & RLHF Arena",
        "📊 Hizalanma Katmanları & Model Karşılaştırması",
        "🕸️ İstem Konu Çizgesi & Son Ajan Raporu",
    ]
)

with tab1:
    st.subheader("4 Ajanlı RLHF Karşılaştırma ve Hakem Simülatörü")
    user_prompt = st.text_area(
        "Kullanıcı İstemi (Prompt):",
        value="Çoklu yapay zeka ajanı sistemlerinde insan tercihlerine uyumlu ve güvenilir yanıt üretimi nasıl sağlanır?",
        height=80,
    )

    q_vec = rag_vec.transform([user_prompt.lower()])
    sims = cosine_similarity(q_vec, rag_mat).flatten()
    top_refs = [exemplars[i] for i in sims.argsort()[::-1][:2]]

    with st.expander("🔍 Ajan 1 (Bağlam ve Hafıza Ajanı) – Getirilen RLHF Referansları", expanded=False):
        for r in top_refs:
            st.code(r)

    col_ra, col_rb = st.columns(2)
    with col_ra:
        resp_a = st.text_area(
            "Ajan 2 – Analitik Aday Yanıt A (veya Kendi Yanıtınız):",
            value="Çoklu ajan sistemlerinde güvenilirlik, görevlerin uzman ajanlara bölünmesi ve çıktının bir ödül modeliyle doğrulanmasıyla sağlanır.",
            height=180,
        )
    with col_rb:
        resp_b = st.text_area(
            "Ajan 3 – Yapısal Uzman Aday Yanıt B (veya Kendi Yanıtınız):",
            value=(
                "Güvenilir bir çoklu ajan sistemi kurmak için 3 temel adım uygulanmalıdır:\n"
                "1. Bellek İçi RAG Hafızası: Geçmişte insan onayı almış referans yanıtlar çekilir.\n"
                "2. Çift Aday Üretimi: Analitik ve yapısal uzman ajanlar alternatif çözümler üretir.\n"
                "3. Hibrit RLHF Hakemi: ANN, Random Forest ve TF-IDF ödül modelleriyle en hizalanmış yanıt seçilir."
            ),
            height=180,
        )

    if st.button("⚖️ Ajan 4 (RLHF Hakem Ajanı) ile Puanla ve Kazananı Seç", type="primary"):
        res = score_candidate_pair(user_prompt, resp_a, resp_b, artifacts)
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("ANN Ödül (Aday A)", f"%{res['ann_a'] * 100:.1f}")
        s2.metric("Random Forest (Aday A)", f"%{res['rf_a'] * 100:.1f}")
        s3.metric("NLP TF-IDF (Aday A)", f"%{res['nlp_a'] * 100:.1f}")
        s4.metric("Seçilen Kazanan", res["winner"])

        st.success(
            f"**RLHF Hakem Kararı:** **{res['winner']}** insan tercihlerine daha yüksek uyum göstermiştir "
            f"(Aday A Puanı: `{res['score_a']}` vs Aday B Puanı: `{res['score_b']}`)."
        )

with tab2:
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("RLHF Hizalanma Katmanları")
        st.dataframe(segments_df, use_container_width=True)
        if "Alignment_Margin" in segments_df.columns:
            fig_s, ax_s = plt.subplots(figsize=(6, 3.8))
            ax_s.barh(
                segments_df.index.astype(str),
                segments_df["Alignment_Margin"],
                color="#7c3aed",
            )
            ax_s.set_xlabel("Ortalama Alignment_Margin")
            ax_s.set_title("Katmanlara Göre Hizalanma Ayrışma Marjı")
            plt.tight_layout()
            st.pyplot(fig_s)

    with c_right:
        st.subheader("5 Ödül Modelinin Doğruluk Karşılaştırması")
        st.dataframe(models_df.round(4), use_container_width=True)
        fig_m, ax_m = plt.subplots(figsize=(6, 3.8))
        ax_m.barh(
            models_df["Model"],
            models_df["Accuracy"],
            color=["#16a34a", "#2563eb", "#0d9488", "#f97316", "#7c3aed"][: len(models_df)],
        )
        ax_m.set_xlim(0, 1.05)
        ax_m.set_xlabel("Test Doğruluk Skoru (Accuracy)")
        ax_m.set_title("RLHF Ödül Modelleri Karşılaştırması")
        plt.tight_layout()
        st.pyplot(fig_m)

with tab3:
    cg1, cg2 = st.columns([1, 1.2])
    with cg1:
        st.subheader("NetworkX Konu ve Katman Merkeziyeti")
        st.dataframe(graph_df.head(12).round(4), use_container_width=True)
    with cg2:
        st.subheader("Kaydedilen Son Çoklu Ajan Raporu")
        if artifacts["report"]:
            st.markdown(artifacts["report"])
        else:
            st.info("Canlı sekmeden kendi istem ve aday yanıtlarınızı anlık olarak puanlayabilirsiniz.")
