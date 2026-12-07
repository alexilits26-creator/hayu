import io
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from kmodes.kmodes import KModes
from kmodes.kprototypes import KPrototypes
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from scipy.stats import chi2_contingency
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")

ALGOS = ["K-Means", "K-Medoids", "K-Modes", "K-Prototypes", "DBSCAN", "Gaussian Mixture Model (GMM)"]
COST_NAME = {
    "K-Means": "SSE (inertia)",
    "K-Medoids": "Total jarak ke medoid",
    "K-Modes": "Cost (ketidakcocokan)",
    "K-Prototypes": "Cost gabungan",
    "Gaussian Mixture Model (GMM)": "BIC",
}
NO_TARGET = "(tidak ada)"
SEED = 42


@st.cache_data(show_spinner=False)
def read_table(content, name):
    buffer = io.BytesIO(content)
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(buffer)
    return pd.read_csv(buffer, sep=None, engine="python", encoding_errors="replace")


@st.cache_data(show_spinner=False)
def read_url(url):
    url = url.strip()
    if "github.com" in url and "/blob/" in url:
        url = url.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/")
    if url.lower().split("?")[0].endswith((".xlsx", ".xls")):
        return pd.read_excel(url)
    return pd.read_csv(url, sep=None, engine="python", encoding_errors="replace")


def clean_data(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df.dropna(axis=1, how="all")
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            s = df[col].astype(str).str.strip()
            s = s.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NaN": np.nan})
            converted = pd.to_numeric(s, errors="coerce")
            if s.notna().sum() > 0 and converted.notna().sum() >= 0.9 * s.notna().sum():
                df[col] = converted
            else:
                df[col] = s
    return df


def id_like(df):
    n = len(df)
    out = []
    for c in df.columns:
        s = df[c]
        u = s.nunique()
        if u == n and not pd.api.types.is_float_dtype(s):
            out.append(c)
        elif not pd.api.types.is_numeric_dtype(s) and u > 0.5 * n and u > 50:
            out.append(c)
    return out


def auto_columns(df, exclude=()):
    skip = set(id_like(df)) | set(exclude)
    num, cat = [], []
    for c in df.columns:
        if c in skip:
            continue
        u = df[c].nunique()
        if u < 2:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) and u > 10:
            num.append(c)
        elif u <= 30:
            cat.append(c)
    return num, cat


def is_basket(df):
    cols = [c for c in df.columns if c not in id_like(df)]
    if len(cols) < 3:
        return False
    return all(set(df[c].dropna().unique()) <= {0, 1, True, False} for c in cols)


def prepare(df, num_cols, cat_cols, standardize):
    data = df[num_cols + cat_cols].dropna().copy()
    if num_cols:
        num = data[num_cols].to_numpy(float)
        if standardize:
            num = StandardScaler().fit_transform(num)
    else:
        num = np.empty((len(data), 0))
    if cat_cols:
        cat = OrdinalEncoder().fit_transform(data[cat_cols].astype(str)).astype(int)
    else:
        cat = np.empty((len(data), 0), dtype=int)
    return data, num, cat


def mixed_distance(num, cat):
    n = len(num)
    dist = np.zeros((n, n))
    p = num.shape[1] + cat.shape[1]
    if num.shape[1]:
        rng = np.ptp(num, axis=0)
        rng[rng == 0] = 1
        for j in range(num.shape[1]):
            dist += np.abs(num[:, [j]] - num[:, j][None, :]) / rng[j]
    for j in range(cat.shape[1]):
        dist += cat[:, [j]] != cat[:, j][None, :]
    return dist / p


def kmedoids(X, k, max_iter=50):
    n = len(X)
    rng = np.random.default_rng(SEED)
    sample = np.arange(n) if n <= 2500 else rng.choice(n, 2500, replace=False)
    S = X[sample]
    D = pairwise_distances(S)
    medoids = rng.choice(len(S), k, replace=False)
    for _ in range(max_iter):
        labels = D[:, medoids].argmin(axis=1)
        new = medoids.copy()
        for i in range(k):
            members = np.where(labels == i)[0]
            if len(members):
                new[i] = members[D[np.ix_(members, members)].sum(axis=1).argmin()]
        if set(new) == set(medoids):
            break
        medoids = new
    dist_all = pairwise_distances(X, S[medoids])
    labels = dist_all.argmin(axis=1)
    return labels, dist_all.min(axis=1).sum()


def fit_model(algo, k, num, cat, fast=False):
    if algo == "K-Means":
        m = KMeans(n_clusters=k, n_init=5 if fast else 10, random_state=SEED).fit(num)
        return m.labels_, m.inertia_
    if algo == "K-Medoids":
        return kmedoids(num, k)
    if algo == "K-Modes":
        m = KModes(n_clusters=k, init="Cao", n_init=1 if fast else 3, random_state=SEED).fit(cat)
        return m.labels_, m.cost_
    if algo == "K-Prototypes":
        X = np.column_stack([num, cat])
        idx = list(range(num.shape[1], X.shape[1]))
        m = KPrototypes(n_clusters=k, init="Cao", n_init=1, random_state=SEED).fit(X, categorical=idx)
        return m.labels_, m.cost_
    m = GaussianMixture(n_components=k, random_state=SEED).fit(num)
    return m.predict(num), m.bic(num)


def cluster_silhouette(num, cat, labels):
    idx = np.where(labels != -1)[0]
    if len(idx) > 2000:
        idx = np.random.default_rng(SEED).choice(idx, 2000, replace=False)
    sub = labels[idx]
    if len(set(sub)) < 2:
        return np.nan
    if cat.shape[1]:
        return silhouette_score(mixed_distance(num[idx], cat[idx]), sub, metric="precomputed")
    return silhouette_score(num[idx], sub)


def knee_point(ks, costs):
    x = np.array(ks, float)
    y = np.array(costs, float)
    if len(x) < 3 or y.max() == y.min():
        return int(ks[0])
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    chord = yn[0] + (yn[-1] - yn[0]) * (xn - xn[0]) / (xn[-1] - xn[0])
    return int(ks[int(np.abs(yn - chord).argmax())])


def compute_elbow(algo, num, cat, max_k, progress=None):
    n = len(num)
    if n > 3000:
        idx = np.random.default_rng(SEED).choice(n, 3000, replace=False)
        num, cat = num[idx], cat[idx]
    ks = list(range(2, max_k + 1))
    rows = []
    for i, k in enumerate(ks):
        labels, cost = fit_model(algo, k, num, cat, fast=True)
        rows.append({"K": k, "Cost": cost, "Silhouette": cluster_silhouette(num, cat, labels)})
        if progress:
            progress.progress((i + 1) / len(ks))
    return pd.DataFrame(rows)


def kdistance(num, min_samples):
    n = min(len(num), 5000)
    X = num[np.random.default_rng(SEED).choice(len(num), n, replace=False)] if len(num) > n else num
    dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    return np.sort(dist[:, -1])


def cluster_profile(data, labels, num_cols, cat_cols):
    d = data.copy()
    d["cluster"] = labels
    g = d.groupby("cluster")
    out = g.size().rename("Jumlah").to_frame()
    out["Proporsi (%)"] = (out["Jumlah"] / out["Jumlah"].sum() * 100).round(2)
    if num_cols:
        out = out.join(g[num_cols].mean().round(3))
    for c in cat_cols:
        out[c] = g[c].agg(lambda s: s.mode().iat[0])
    return out


def pca_points(data, num, cat_cols):
    parts = [num] if num.shape[1] else []
    if cat_cols:
        parts.append(pd.get_dummies(data[cat_cols].astype(str)).to_numpy(float))
    viz = StandardScaler().fit_transform(np.hstack(parts))
    if viz.shape[1] < 2:
        return np.column_stack([viz[:, 0], np.zeros(len(viz))]), None
    pca = PCA(n_components=2, random_state=SEED)
    return pca.fit_transform(viz), pca.explained_variance_ratio_


def draw_elbow(elbow, algo):
    ks = elbow["K"].tolist()
    knee = knee_point(ks, elbow["Cost"].tolist())
    best = int(elbow.loc[elbow["Silhouette"].idxmax(), "K"]) if elbow["Silhouette"].notna().any() else knee
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(ks, elbow["Cost"], "o-")
    ax[0].axvline(knee, color="tomato", ls="--", label=f"siku K={knee}")
    ax[0].set(title=f"Elbow: {COST_NAME[algo]}", xlabel="K", ylabel=COST_NAME[algo])
    ax[0].legend()
    ax[1].plot(ks, elbow["Silhouette"], "o-", color="seagreen")
    ax[1].axvline(best, color="tomato", ls="--", label=f"terbaik K={best}")
    ax[1].set(title="Silhouette", xlabel="K", ylabel="skor")
    ax[1].legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    return knee, best


def show_cluster_result(data, labels, num, cat, num_cols, cat_cols, algo):
    n_clusters = len(set(labels) - {-1})
    noise = int((labels == -1).sum())
    sil = cluster_silhouette(num, cat, labels)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah cluster", n_clusters)
    c2.metric("Silhouette", "-" if np.isnan(sil) else f"{sil:.3f}")
    if num.shape[1] and not cat.shape[1] and noise == 0 and n_clusters > 1:
        c3.metric("Davies-Bouldin", f"{davies_bouldin_score(num, labels):.3f}")
    else:
        c3.metric("Davies-Bouldin", "-")
    c4.metric("Noise", noise)
    st.caption("Silhouette: makin dekat 1 makin baik. Davies-Bouldin: makin kecil makin baik.")
    prof = cluster_profile(data, labels, num_cols, cat_cols)
    st.subheader("Profil cluster")
    st.dataframe(prof, width="stretch")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        prof["Jumlah"].plot.bar(ax=ax, color="steelblue")
        ax.set(title="Ukuran cluster", xlabel="cluster", ylabel="jumlah")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        pts, ratio = pca_points(data, num, cat_cols)
        fig, ax = plt.subplots(figsize=(5, 3.6))
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=labels, cmap="tab10", s=12)
        ax.set(title="Sebaran cluster (PCA 2D)", xlabel="PC1", ylabel="PC2")
        fig.colorbar(sc, ax=ax, label="cluster")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        if ratio is not None:
            st.caption(f"Variansi dijelaskan PC1+PC2: {ratio.sum() * 100:.1f}%")


def to_ipynb(cells):
    nb = {
        "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                   "source": c.splitlines(True)} for c in cells],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    return json.dumps(nb, indent=1)


def base_cell(source, imports):
    excel = source.lower().split("?")[0].endswith((".xlsx", ".xls"))
    reader = f"pd.read_excel({source!r})" if excel else f"pd.read_csv({source!r}, sep=None, engine=\"python\")"
    clean = [
        "df.columns = [str(c).strip() for c in df.columns]",
        "df = df.loc[:, ~df.columns.str.startswith('Unnamed')].dropna(axis=1, how='all')",
        "for c in df.select_dtypes(exclude=['number', 'bool']).columns:",
        "    s = df[c].astype(str).str.strip().replace({'': np.nan, 'nan': np.nan, 'None': np.nan})",
        "    conv = pd.to_numeric(s, errors='coerce')",
        "    df[c] = conv if s.notna().sum() > 0 and conv.notna().sum() >= 0.9 * s.notna().sum() else s",
    ]
    return "\n".join(imports + ["", f"df = {reader}"] + clean + ["df.head()"])


def notebook_cells(algo, source, num_cols, cat_cols, std, k, max_k, eps, ms):
    use_num = algo != "K-Modes"
    use_cat = algo in ("K-Modes", "K-Prototypes")
    nc = num_cols if use_num else []
    cc = cat_cols if use_cat else []
    imports = ["import numpy as np", "import pandas as pd", "import matplotlib.pyplot as plt",
               "from sklearn.preprocessing import StandardScaler, OrdinalEncoder",
               "from sklearn.metrics import silhouette_score"]
    extra = {
        "K-Means": ["from sklearn.cluster import KMeans"],
        "K-Medoids": ["from sklearn_extra.cluster import KMedoids"],
        "K-Modes": ["from kmodes.kmodes import KModes"],
        "K-Prototypes": ["from kmodes.kprototypes import KPrototypes"],
        "DBSCAN": ["from sklearn.cluster import DBSCAN", "from sklearn.neighbors import NearestNeighbors"],
        "Gaussian Mixture Model (GMM)": ["from sklearn.mixture import GaussianMixture"],
    }[algo]
    cells = [base_cell(source, imports + extra)]
    prep = [f"num_cols = {nc}", f"cat_cols = {cc}", "data = df[num_cols + cat_cols].dropna().copy()"]
    if nc:
        prep.append("X_num = StandardScaler().fit_transform(data[num_cols])" if std else "X_num = data[num_cols].to_numpy(float)")
    if cc:
        prep.append("X_cat = data[cat_cols].astype(str).to_numpy()")
    if algo in ("K-Means", "K-Medoids", "DBSCAN", "Gaussian Mixture Model (GMM)"):
        prep.append("X = X_num")
    elif algo == "K-Modes":
        prep.append("X = X_cat")
    else:
        prep += ["X = np.column_stack([X_num, X_cat])", "cat_idx = list(range(len(num_cols), X.shape[1]))"]
    cells.append("\n".join(prep))
    if algo == "DBSCAN":
        cells.append("\n".join([
            f"dist, _ = NearestNeighbors(n_neighbors={ms}).fit(X).kneighbors(X)",
            "plt.plot(np.sort(dist[:, -1]))",
            f"plt.xlabel('data terurut'); plt.ylabel('jarak ke tetangga ke-{ms}'); plt.title('k-distance'); plt.show()"]))
        cells.append("\n".join([
            f"model = DBSCAN(eps={eps}, min_samples={ms})",
            "labels = model.fit_predict(X)",
            "data['cluster'] = labels",
            "print('cluster:', len(set(labels) - {-1}), '| noise:', (labels == -1).sum())",
            "mask = labels != -1",
            "if len(set(labels[mask])) > 1:",
            "    print('silhouette:', silhouette_score(X[mask], labels[mask]))",
            "data.groupby('cluster')[num_cols].mean()"]))
        return cells
    fit_body = {
        "K-Means": ["m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)", "return m.labels_, m.inertia_"],
        "K-Medoids": ["m = KMedoids(n_clusters=k, random_state=42).fit(X)", "return m.labels_, m.inertia_"],
        "K-Modes": ["m = KModes(n_clusters=k, init='Cao', n_init=3, random_state=42).fit(X)", "return m.labels_, m.cost_"],
        "K-Prototypes": ["m = KPrototypes(n_clusters=k, init='Cao', n_init=1, random_state=42).fit(X, categorical=cat_idx)",
                         "return m.labels_, m.cost_"],
        "Gaussian Mixture Model (GMM)": ["m = GaussianMixture(n_components=k, random_state=42).fit(X)",
                                         "return m.predict(X), m.bic(X)"],
    }[algo]
    cells.append("\n".join(["def fit(k):"] + ["    " + ln for ln in fit_body]))
    if algo in ("K-Means", "K-Medoids", "Gaussian Mixture Model (GMM)"):
        sil = "silhouette_score(X, labels)"
    elif algo == "K-Modes":
        sil = "silhouette_score(OrdinalEncoder().fit_transform(X), labels, metric='hamming')"
    else:
        sil = "np.nan"
    cells.append("\n".join([
        "ks = list(range(2, %d))" % (max_k + 1),
        "costs, sils = [], []",
        "for k in ks:",
        "    labels, cost = fit(k)",
        "    costs.append(cost)",
        f"    sils.append({sil})",
        "fig, ax = plt.subplots(1, 2, figsize=(11, 4))",
        f"ax[0].plot(ks, costs, 'o-'); ax[0].set(title='Elbow', xlabel='K', ylabel={COST_NAME[algo]!r})",
        "ax[1].plot(ks, sils, 'o-', color='seagreen'); ax[1].set(title='Silhouette', xlabel='K')",
        "plt.tight_layout(); plt.show()"]))
    cells.append("\n".join([
        f"K = {k}",
        "labels, cost = fit(K)",
        "data['cluster'] = labels",
        "print('cost:', cost)",
        f"print('silhouette:', {sil})",
        "profil = data.groupby('cluster').agg(jumlah=(data.columns[0], 'size'))",
        "for c in num_cols:",
        "    profil[c] = data.groupby('cluster')[c].mean()",
        "for c in cat_cols:",
        "    profil[c] = data.groupby('cluster')[c].agg(lambda s: s.mode().iat[0])",
        "profil"]))
    return cells


def notebook_cells_rules(source, p):
    info, q = p["info"], p["params"]
    imports = ["import numpy as np", "import pandas as pd", "import matplotlib.pyplot as plt",
               "from mlxtend.frequent_patterns import fpgrowth, apriori, association_rules"]
    mine_fn = "fpgrowth" if q.get("algo", "FP-Growth") == "FP-Growth" else "apriori"
    cells = [base_cell(source, imports)]
    if info["basket_mode"]:
        prep = [f"cols = {info['cols']}", "basket = df[cols].fillna(0).astype(bool)"]
    else:
        prep = [f"cat_cols = {info['cat_cols']}", f"bin_cols = {info['bin_cols']}", "parts = []",
                "for c in cat_cols:", "    s = df[c].dropna().astype(str)",
                "    parts.append(pd.get_dummies(s, prefix=c, prefix_sep='=').reindex(df.index, fill_value=False).astype(bool))",
                "for c in bin_cols:",
                "    s = pd.qcut(df[c].dropna().rank(method='first'), 3, labels=['rendah', 'sedang', 'tinggi']).astype(str)",
                "    parts.append(pd.get_dummies(s, prefix=c, prefix_sep='=').reindex(df.index, fill_value=False).astype(bool))",
                "basket = pd.concat(parts, axis=1)"]
    prep += ["if basket.shape[1] > 150:", "    basket = basket[basket.mean().sort_values(ascending=False).index[:150]]",
             "basket.shape"]
    cells.append("\n".join(prep))
    cells.append("\n".join([
        f"freq = {mine_fn}(basket, min_support={q['min_support']}, use_colnames=True, max_len={q['max_len']})",
        "freq.sort_values('support', ascending=False).head(15)"]))
    cells.append("\n".join([
        f"rules = association_rules(freq, metric='confidence', min_threshold={q['min_conf']})",
        f"rules = rules[rules['lift'] >= {q['min_lift']}].sort_values('lift', ascending=False)",
        "rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(20)"]))
    cells.append("\n".join([
        "plt.scatter(rules['support'], rules['confidence'], c=rules['lift'], cmap='viridis')",
        "plt.colorbar(label='lift'); plt.xlabel('support'); plt.ylabel('confidence')",
        "plt.title('Support vs Confidence'); plt.show()"]))
    return cells


def notebook_cells_nb(source, p):
    nc, cc = p["num_cols"], p["cat_cols"]
    imports = ["import numpy as np", "import pandas as pd", "import matplotlib.pyplot as plt",
               "from sklearn.model_selection import train_test_split", "from sklearn.preprocessing import OrdinalEncoder",
               "from sklearn.naive_bayes import CategoricalNB, GaussianNB",
               "from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay"]
    cells = [base_cell(source, imports)]
    cells.append("\n".join([
        f"target = {p['target']!r}", f"num_cols = {nc}", f"cat_cols = {cc}",
        "data = df[num_cols + cat_cols + [target]].dropna()",
        "X = data[num_cols + cat_cols]", "y = data[target].astype(str)",
        "strat = y if y.value_counts().min() >= 2 else None",
        f"X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size={p['test_size']}, stratify=strat, random_state=42)"]))
    lines, terms = [], []
    if cc:
        lines += ["enc = OrdinalEncoder(categories=[sorted(X[c].astype(str).unique()) for c in cat_cols])",
                  "enc.fit(X[cat_cols].astype(str))",
                  "def encode(d):", "    return enc.transform(d[cat_cols].astype(str)).astype(int)",
                  f"cnb = CategoricalNB(alpha={p['alpha']}, min_categories=[len(c) for c in enc.categories_]).fit(encode(X_tr), y_tr)"]
        terms.append("cnb.predict_joint_log_proba(encode(d))")
    if nc:
        lines.append("gnb = GaussianNB().fit(X_tr[num_cols].to_numpy(float), y_tr)")
        terms.append("gnb.predict_joint_log_proba(d[num_cols].to_numpy(float))")
    expr = " + ".join(terms) + (" - cnb.class_log_prior_" if cc and nc else "")
    ref = "cnb" if cc else "gnb"
    lines += ["def log_joint(d):", f"    return {expr}",
              "def predict_proba(d):", "    j = log_joint(d)", "    j = j - j.max(axis=1, keepdims=True)",
              "    p = np.exp(j)", "    return p / p.sum(axis=1, keepdims=True)",
              "def predict(d):", f"    return {ref}.classes_[log_joint(d).argmax(axis=1)]"]
    cells.append("\n".join(lines))
    cells.append("\n".join([
        "pred = predict(X_te)", "print('akurasi:', accuracy_score(y_te, pred))",
        "print('baseline:', y_te.value_counts(normalize=True).max())",
        "print(classification_report(y_te, pred, zero_division=0))",
        "ConfusionMatrixDisplay.from_predictions(y_te, pred)", "plt.show()"]))
    row = {c: round(p["ranges"][c][2], 4) for c in nc}
    row.update({c: p["categories"][c][0] for c in cc})
    cells.append("\n".join([
        f"baru = pd.DataFrame([{row!r}])", "print(predict(baru)[0])",
        f"print(dict(zip({ref}.classes_, predict_proba(baru)[0].round(4))))"]))
    return cells


def excel_bytes(sheets):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, (frame, with_index) in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=with_index)
    return buffer.getvalue()


def download_section(stem, sheets, cells, key):
    st.divider()
    st.subheader("⬇️ Unduh hasil")
    a, b = st.columns(2)
    a.download_button("Unduh hasil analisis (Excel)", excel_bytes(sheets), f"{stem}.xlsx",
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                      key=f"{key}_xlsx", width="stretch")
    b.download_button("Unduh kode notebook (.ipynb)", to_ipynb(cells), f"{stem}.ipynb", "application/json",
                      key=f"{key}_ipynb", width="stretch")
    with st.expander("Lihat kode notebook"):
        for i, c in enumerate(cells, 1):
            st.markdown(f"**Sel {i}**")
            st.code(c, language="python")


def settings_frame(settings):
    return pd.DataFrame({"Parameter": list(settings), "Nilai": [str(v) for v in settings.values()]}), False


def cluster_sheets(data, labels, num_cols, cat_cols, elbow, settings):
    sheets = {
        "Pengaturan": settings_frame(settings),
        "Profil cluster": (cluster_profile(data, labels, num_cols, cat_cols), True),
        "Data + cluster": (data.assign(cluster=labels), False),
    }
    if elbow is not None:
        sheets["Elbow"] = (elbow, False)
    return sheets


def rules_text(rules):
    if rules.empty:
        return pd.DataFrame()
    out = rules.sort_values("lift", ascending=False).copy()
    out["antecedents"] = out["antecedents"].apply(itemset_text)
    out["consequents"] = out["consequents"].apply(itemset_text)
    return out


def auto_package(mode, p, source):
    if mode == "Clustering":
        settings = {"Sumber data": source, "Algoritma": p["algo"], "K": p["k"],
                    "Fitur numerik": ", ".join(p["num_cols"]), "Fitur kategorik": ", ".join(p["cat_cols"])}
        sheets = cluster_sheets(p["data"], p["labels"], p["num_cols"], p["cat_cols"], p["elbow"], settings)
        cells = notebook_cells(p["algo"], source, p["num_cols"], p["cat_cols"], True, p["k"], p["max_k"], 0.8, 5)
        return sheets, cells, "hasil_clustering"
    if mode == "Association Rules":
        freq = p["freq"].copy()
        if not freq.empty:
            freq["itemsets"] = freq["itemsets"].apply(itemset_text)
        settings = {"Sumber data": source, **{k: v for k, v in p["params"].items()}}
        sheets = {"Pengaturan": settings_frame(settings), "Rules": (rules_text(p["rules"]), False),
                  "Frequent itemsets": (freq, False)}
        return sheets, notebook_cells_rules(source, p), "hasil_association_rules"
    summary = pd.DataFrame({"Metrik": ["Target", "Akurasi data uji", "Baseline kelas mayoritas", "Data latih", "Data uji",
                                       "Alpha", "Fitur numerik", "Fitur kategorik"],
                            "Nilai": [p["target"], round(p["acc"], 4), round(p["baseline"], 4), p["n_train"], p["n_test"],
                                      p["alpha"], ", ".join(p["num_cols"]), ", ".join(p["cat_cols"])]})
    sheets = {"Ringkasan": (summary, False), "Classification report": (p["report"], True),
              "Confusion matrix": (pd.DataFrame(p["cm"], index=p["labels"], columns=p["labels"]), True)}
    return sheets, notebook_cells_nb(source, p), "hasil_naive_bayes"


def sidebar_data(title):
    st.sidebar.subheader(title)
    source = st.sidebar.radio("Sumber data", ["Upload file", "URL (CSV/Excel)"], horizontal=True)
    raw, name = None, None
    try:
        if source == "Upload file":
            f = st.sidebar.file_uploader("File data", type=["csv", "txt", "xlsx", "xls"])
            if f is not None:
                raw, name = read_table(f.getvalue(), f.name), f.name
        else:
            url = st.sidebar.text_input("URL file data", placeholder="https://.../data.csv")
            if url:
                raw, name = read_url(url), url.strip()
    except Exception as e:
        st.sidebar.error(f"Gagal membaca data: {e}")
    if raw is None:
        return None, None
    return clean_data(raw), name


def page_clustering(df, name):
    st.title("🎯 Clustering dengan Elbow Method")
    st.caption("Alur: 1) pilih data & algoritma → 2) hitung Elbow untuk menentukan K → 3) jalankan clustering → "
               "4) evaluasi → 5) salin kode notebook (.ipynb).")
    algo = st.sidebar.selectbox("Algoritma", ALGOS)
    skip = set(id_like(df))
    numeric_options = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in skip]
    num_cols, cat_cols = [], []
    if algo != "K-Modes":
        num_cols = st.sidebar.multiselect("Fitur numerik", numeric_options, default=numeric_options[:3])
    if algo in ("K-Modes", "K-Prototypes"):
        cat_options = [c for c in df.columns if c not in skip and c not in num_cols]
        default_cat = [c for c in cat_options if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 30][:3]
        cat_cols = st.sidebar.multiselect("Fitur kategorik", cat_options, default=default_cat)
    std = st.sidebar.checkbox("Standardisasi fitur numerik", value=True) if num_cols else False
    max_k = st.sidebar.number_input("K maksimum untuk Elbow", min_value=3, max_value=15, value=8)
    eps, ms, k = 0.8, 5, 3
    if algo == "DBSCAN":
        eps = st.sidebar.number_input("eps", min_value=0.01, value=0.8, step=0.05)
        ms = int(st.sidebar.number_input("min_samples", min_value=2, value=5))
    else:
        k = int(st.sidebar.number_input("Jumlah cluster (K)", min_value=2, max_value=20, value=3))

    needs_num = algo != "K-Modes"
    needs_cat = algo in ("K-Modes", "K-Prototypes")
    if needs_num and not num_cols:
        st.warning("Pilih minimal satu fitur numerik di sidebar.")
        return
    if needs_cat and not cat_cols:
        st.warning("Pilih minimal satu fitur kategorik di sidebar.")
        return

    with st.expander("Pratinjau data", expanded=False):
        st.write(f"{df.shape[0]:,} baris × {df.shape[1]} kolom")
        st.dataframe(df.head(20), width="stretch")

    data, num, cat = prepare(df, num_cols, cat_cols, std)
    if len(data) < 10:
        st.error("Data valid terlalu sedikit setelah baris kosong dibuang.")
        return
    sig = (name, df.shape, algo, tuple(num_cols), tuple(cat_cols), std, int(max_k))
    state = st.session_state.setdefault("c1", {})
    if state.get("sig") != sig:
        state.clear()
        state["sig"] = sig

    tab1, tab2, tab3 = st.tabs(["1️⃣ Elbow", "2️⃣ Clustering & Evaluasi", "3️⃣ Kode Notebook"])

    with tab1:
        if algo == "DBSCAN":
            st.info("DBSCAN tidak memakai K. Gunakan grafik k-distance: pilih eps di titik siku kurva.")
            if st.button("Hitung k-distance", type="primary"):
                state["kdist"] = kdistance(num, ms)
            if "kdist" in state:
                fig, ax = plt.subplots(figsize=(7, 3.6))
                ax.plot(state["kdist"])
                ax.set(title=f"k-distance (k={ms})", xlabel="data terurut", ylabel=f"jarak ke tetangga ke-{ms}")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
        else:
            if len(data) > 3000:
                st.caption("Data > 3.000 baris: Elbow dihitung pada sampel acak 3.000 baris agar cepat.")
            if st.button("Hitung Elbow", type="primary"):
                bar = st.progress(0.0)
                with st.spinner("Menghitung Elbow..."):
                    state["elbow"] = compute_elbow(algo, num, cat, int(max_k), bar)
                bar.empty()
            if "elbow" in state:
                knee, best = draw_elbow(state["elbow"], algo)
                st.success(f"Saran: metode siku → K = {knee}; silhouette tertinggi → K = {best}.")
                st.dataframe(state["elbow"].rename(columns={"Cost": COST_NAME[algo]}).round(4), width="stretch")

    with tab2:
        if st.button("Jalankan clustering", type="primary"):
            with st.spinner("Menjalankan clustering..."):
                if algo == "DBSCAN":
                    labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(num)
                else:
                    labels, _ = fit_model(algo, k, num, cat)
            state["result"] = {"labels": labels, "k": k, "eps": eps, "ms": ms}
        res = state.get("result")
        if res is not None:
            show_cluster_result(data, res["labels"], num, cat, num_cols, cat_cols, algo)
            settings = {"Sumber data": name, "Algoritma": algo, "K": "-" if algo == "DBSCAN" else res["k"],
                        "eps": res["eps"] if algo == "DBSCAN" else "-", "min_samples": res["ms"] if algo == "DBSCAN" else "-",
                        "Fitur numerik": ", ".join(num_cols), "Fitur kategorik": ", ".join(cat_cols),
                        "Standardisasi": std}
            download_section(
                "hasil_clustering",
                cluster_sheets(data, res["labels"], num_cols, cat_cols, state.get("elbow"), settings),
                notebook_cells(algo, name, num_cols, cat_cols, std, res["k"], int(max_k), res["eps"], res["ms"]),
                "p1")
        else:
            st.info("Klik **Jalankan clustering** setelah menentukan K.")

    with tab3:
        cells = notebook_cells(algo, name, num_cols, cat_cols, std, k, int(max_k), eps, ms)
        for i, c in enumerate(cells, 1):
            st.markdown(f"**Sel {i}**")
            st.code(c, language="python")
        st.download_button("⬇️ Unduh notebook (.ipynb)", to_ipynb(cells), "clustering.ipynb", "application/json",
                           key="p1_live_ipynb")
        if algo == "K-Medoids":
            st.caption("Kode notebook K-Medoids memerlukan: pip install scikit-learn-extra")


class MixedNB:
    def __init__(self, num_cols, cat_cols, categories, alpha=1.0):
        self.num_cols, self.cat_cols, self.alpha = num_cols, cat_cols, alpha
        self.min_cat = [len(categories[c]) for c in cat_cols]
        self.encoder = OrdinalEncoder(categories=[categories[c] for c in cat_cols]) if cat_cols else None

    def _cat(self, X):
        return self.encoder.transform(X[self.cat_cols].astype(str)).astype(int)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        if self.cat_cols:
            self.encoder.fit(X[self.cat_cols].astype(str))
            self.cnb = CategoricalNB(alpha=self.alpha, min_categories=self.min_cat).fit(self._cat(X), y)
        if self.num_cols:
            self.gnb = GaussianNB().fit(X[self.num_cols].to_numpy(float), y)
        return self

    def log_joint(self, X):
        parts = []
        if self.cat_cols:
            parts.append(self.cnb.predict_joint_log_proba(self._cat(X)))
        if self.num_cols:
            parts.append(self.gnb.predict_joint_log_proba(X[self.num_cols].to_numpy(float)))
        if len(parts) == 2:
            return parts[0] + parts[1] - self.cnb.class_log_prior_
        return parts[0]

    def predict_proba(self, X):
        jll = self.log_joint(X)
        jll = jll - jll.max(axis=1, keepdims=True)
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.log_joint(X).argmax(axis=1)]


def build_basket(df, max_items=150):
    skip = set(id_like(df))
    info = {"basket_mode": False, "cols": [], "cat_cols": [], "bin_cols": []}
    if is_basket(df):
        info["basket_mode"] = True
        info["cols"] = [c for c in df.columns if c not in skip]
        basket = df[info["cols"]].fillna(0).astype(bool)
    else:
        parts = []
        for c in df.columns:
            if c in skip:
                continue
            s = df[c].dropna()
            u = s.nunique()
            if u < 2 or u > 30 and not pd.api.types.is_numeric_dtype(s):
                continue
            if pd.api.types.is_numeric_dtype(s) and u > 10:
                s = pd.qcut(s.rank(method="first"), 3, labels=["rendah", "sedang", "tinggi"]).astype(str)
                info["bin_cols"].append(c)
            else:
                s = s.astype(str)
                info["cat_cols"].append(c)
            parts.append(pd.get_dummies(s, prefix=c, prefix_sep="=").reindex(df.index, fill_value=False).astype(bool))
        basket = pd.concat(parts, axis=1)
    if basket.shape[1] > max_items:
        basket = basket[basket.mean().sort_values(ascending=False).index[:max_items]]
    return basket, info


def itemset_text(x):
    return ", ".join(sorted(x))


def run_clustering_auto(df, opts):
    num_all, cat_all = auto_columns(df)
    algo = opts["algo"]
    if algo == "Otomatis":
        algo = "K-Prototypes" if num_all and cat_all else ("K-Means" if num_all else "K-Modes")
    num_cols = num_all if algo != "K-Modes" else []
    cat_cols = cat_all if algo in ("K-Modes", "K-Prototypes") else []
    if algo == "K-Prototypes":
        cat_cols = cat_cols[:6]
    if (algo != "K-Modes" and not num_cols) or (algo in ("K-Modes", "K-Prototypes") and not cat_cols):
        raise ValueError(f"Kolom tidak cukup untuk {algo}. Pilih algoritma lain di 'Opsi clustering'.")
    data, num, cat = prepare(df, num_cols, cat_cols, True)
    elbow, k = None, opts["k"]
    if opts["auto_k"]:
        elbow = compute_elbow(algo, num, cat, opts["max_k"])
        k = int(elbow.loc[elbow["Silhouette"].idxmax(), "K"]) if elbow["Silhouette"].notna().any() else knee_point(
            elbow["K"].tolist(), elbow["Cost"].tolist())
    labels, _ = fit_model(algo, k, num, cat)
    return {"algo": algo, "k": k, "elbow": elbow, "data": data, "num": num, "cat": cat,
            "labels": labels, "num_cols": num_cols, "cat_cols": cat_cols, "max_k": opts["max_k"]}


def run_rules_auto(df, opts):
    basket, info = build_basket(df)
    params = {"min_support": opts["min_support"], "min_conf": opts["min_conf"],
              "min_lift": opts["min_lift"], "max_len": opts["max_len"]}
    params["algo"] = opts.get("algo", "FP-Growth")
    freq, _ = mine_itemsets(basket, params["algo"], opts["min_support"], opts["max_len"])
    rules = make_rules(freq, len(basket), opts["min_conf"], opts["min_lift"])
    return {"basket": basket, "freq": freq, "rules": rules, "info": info, "params": params}


def run_nb_auto(df, target, opts):
    y_raw = df[target]
    if pd.api.types.is_numeric_dtype(y_raw) and y_raw.nunique() > 20:
        raise ValueError(f"Kolom target '{target}' bersifat kontinu ({y_raw.nunique()} nilai unik). "
                         "Naive Bayes di sini untuk target kategorik.")
    num_cols, cat_cols = auto_columns(df, exclude=[target])
    if not num_cols and not cat_cols:
        raise ValueError("Tidak ada fitur yang layak dipakai.")
    data = df[num_cols + cat_cols + [target]].dropna()
    y = data[target].astype(str)
    X = data[num_cols + cat_cols]
    categories = {c: sorted(X[c].astype(str).unique()) for c in cat_cols}
    strat = y if y.value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=opts["test_size"], stratify=strat, random_state=SEED)
    model = MixedNB(num_cols, cat_cols, categories, opts["alpha"]).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    report = pd.DataFrame(classification_report(y_te, pred, output_dict=True, zero_division=0)).T.round(3)
    labels = list(model.classes_)
    return {
        "model": model, "num_cols": num_cols, "cat_cols": cat_cols, "categories": categories,
        "acc": accuracy_score(y_te, pred), "baseline": y_te.value_counts(normalize=True).max(),
        "report": report, "cm": confusion_matrix(y_te, pred, labels=labels), "labels": labels,
        "ranges": {c: (float(X[c].min()), float(X[c].max()), float(X[c].median())) for c in num_cols},
        "n_train": len(X_tr), "n_test": len(X_te), "target": target,
        "test_size": opts["test_size"], "alpha": opts["alpha"],
    }


def render_clustering_auto(r):
    st.subheader("Hasil Clustering")
    st.write(f"Algoritma: **{r['algo']}** · K = **{r['k']}** · fitur numerik: {r['num_cols'] or '-'} · "
             f"fitur kategorik: {r['cat_cols'] or '-'}")
    if r["elbow"] is not None:
        draw_elbow(r["elbow"], r["algo"])
    show_cluster_result(r["data"], r["labels"], r["num"], r["cat"], r["num_cols"], r["cat_cols"], r["algo"])


def render_rules_auto(r, top_n):
    st.subheader("Hasil Association Rules")
    st.write(f"Basket: **{r['basket'].shape[0]:,}** transaksi × **{r['basket'].shape[1]}** item · "
             f"frequent itemset: **{len(r['freq'])}**")
    freq, rules = r["freq"], r["rules"]
    if freq.empty:
        st.warning("Tidak ada frequent itemset. Turunkan min support di 'Opsi association rules'.")
        return
    top = freq.sort_values("support", ascending=False).head(15).copy()
    top["itemsets"] = top["itemsets"].apply(itemset_text)
    st.markdown("**Frequent itemset teratas**")
    st.dataframe(top.round(4), width="stretch", hide_index=True)
    if rules.empty:
        st.warning("Tidak ada rule yang lolos ambang confidence / lift. Longgarkan ambang di sidebar.")
        return
    show = rules.sort_values("lift", ascending=False).head(top_n).copy()
    show["antecedents"] = show["antecedents"].apply(itemset_text)
    show["consequents"] = show["consequents"].apply(itemset_text)
    st.markdown(f"**Rules teratas berdasarkan lift** (total {len(rules)})")
    st.dataframe(show[["antecedents", "consequents", "support", "confidence", "lift"]].round(4),
                 width="stretch", hide_index=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis", s=30)
    fig.colorbar(sc, ax=ax, label="lift")
    ax.set(title="Support vs Confidence", xlabel="support", ylabel="confidence")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_nb_auto(r, show_form):
    st.subheader(f"Hasil Klasifikasi Naive Bayes (target: {r['target']})")
    c1, c2, c3 = st.columns(3)
    c1.metric("Akurasi data uji", f"{r['acc']:.3f}")
    c2.metric("Baseline kelas mayoritas", f"{r['baseline']:.3f}")
    c3.metric("Latih / Uji", f"{r['n_train']:,} / {r['n_test']:,}")
    st.write(f"Fitur numerik (Gaussian): {r['num_cols'] or '-'}  \nFitur kategorik (Categorical): {r['cat_cols'] or '-'}")
    left, right = st.columns(2)
    with left:
        st.dataframe(r["report"], width="stretch")
    with right:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ax.imshow(r["cm"], cmap="Blues")
        ax.set_xticks(range(len(r["labels"])), r["labels"])
        ax.set_yticks(range(len(r["labels"])), r["labels"])
        for i in range(r["cm"].shape[0]):
            for j in range(r["cm"].shape[1]):
                ax.text(j, i, r["cm"][i, j], ha="center", va="center")
        ax.set(title="Confusion matrix", xlabel="prediksi", ylabel="aktual")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    if not show_form:
        return
    st.subheader("Prediksi data baru")
    with st.form("form_prediksi"):
        cols = st.columns(3)
        values = {}
        for i, c in enumerate(r["num_cols"] + r["cat_cols"]):
            with cols[i % 3]:
                if c in r["num_cols"]:
                    lo, hi, med = r["ranges"][c]
                    values[c] = st.number_input(c, min_value=lo, max_value=hi, value=med)
                else:
                    values[c] = st.selectbox(c, r["categories"][c])
        submitted = st.form_submit_button("Prediksi")
    if submitted:
        row = pd.DataFrame([values])
        proba = r["model"].predict_proba(row)[0]
        st.success(f"Prediksi: **{r['model'].predict(row)[0]}**")
        st.dataframe(pd.DataFrame({"kelas": r["model"].classes_, "peluang": proba.round(4)}),
                     hide_index=True, width="stretch")


def page_auto(df, name):
    st.title("🔎 Analisis Otomatis")
    st.caption("Pilih mode (atau biarkan otomatis), tentukan kolom target jika ada, lalu klik **Jalankan analisis**.")
    modes = ["Otomatis (tebak dari data)", "Clustering", "Association Rules", "Klasifikasi Naive Bayes"]
    mode = st.sidebar.selectbox("Mode analisis", modes)
    target = st.sidebar.selectbox("Kolom target", [NO_TARGET] + list(df.columns),
                                  help="Isi untuk klasifikasi Naive Bayes. Kosongkan untuk clustering / association rules.")
    with st.sidebar.expander("Opsi clustering"):
        algo = st.selectbox("Algoritma", ["Otomatis", "K-Means", "K-Medoids", "K-Modes", "K-Prototypes",
                                          "Gaussian Mixture Model (GMM)"])
        auto_k = st.checkbox("Pilih K otomatis (silhouette)", value=True)
        k = st.number_input("K manual", min_value=2, max_value=20, value=3, disabled=auto_k)
        max_k = st.slider("K maksimum untuk pencarian", 3, 12, 6)
    with st.sidebar.expander("Opsi association rules"):
        rule_algo = st.selectbox("Algoritma", FP_ALGOS, key="auto_rule_algo")
        min_support = st.number_input("Min support", min_value=0.001, max_value=1.0, value=0.1, step=0.01, format="%.3f")
        min_conf = st.number_input("Min confidence", min_value=0.0, max_value=1.0, value=0.6, step=0.05)
        min_lift = st.number_input("Min lift", min_value=0.0, value=1.1, step=0.1)
        max_len = st.slider("Panjang itemset maksimum", 2, 5, 3)
        top_n = st.slider("Jumlah rule ditampilkan", 5, 50, 20)
    with st.sidebar.expander("Prediksi data baru (Naive Bayes)"):
        test_size = st.slider("Proporsi data uji", 0.1, 0.5, 0.2, 0.05)
        alpha = st.number_input("Laplace smoothing (alpha)", min_value=0.0, value=1.0, step=0.5)
        show_form = st.checkbox("Tampilkan form prediksi", value=True)

    run = st.sidebar.button("▶ Jalankan analisis", type="primary")

    if run:
        if mode.startswith("Otomatis"):
            if target != NO_TARGET:
                chosen, reason = "Klasifikasi Naive Bayes", f"Kolom target **{target}** dipilih."
            elif is_basket(df):
                chosen, reason = "Association Rules", "Semua kolom bernilai 0/1, terdeteksi sebagai data keranjang belanja."
            else:
                chosen, reason = "Clustering", "Tidak ada kolom target dan data bukan format 0/1."
        else:
            chosen, reason = mode, "Dipilih manual."
        if chosen == "Klasifikasi Naive Bayes" and target == NO_TARGET:
            st.error("Pilih kolom target untuk klasifikasi Naive Bayes.")
            return
        try:
            with st.spinner(f"Menjalankan {chosen}..."):
                if chosen == "Clustering":
                    payload = run_clustering_auto(df, {"algo": algo, "auto_k": auto_k, "k": int(k), "max_k": max_k})
                elif chosen == "Association Rules":
                    payload = run_rules_auto(df, {"algo": rule_algo, "min_support": min_support, "min_conf": min_conf,
                                                  "min_lift": min_lift, "max_len": max_len})
                else:
                    payload = run_nb_auto(df, target, {"test_size": test_size, "alpha": alpha})
        except Exception as e:
            st.error(str(e))
            return
        st.session_state["auto"] = {"key": (name, df.shape), "mode": chosen, "reason": reason, "payload": payload}

    res = st.session_state.get("auto")
    if not res or res["key"] != (name, df.shape):
        with st.expander("Pratinjau data", expanded=True):
            st.write(f"{df.shape[0]:,} baris × {df.shape[1]} kolom")
            st.dataframe(df.head(20), width="stretch")
        st.info("Atur opsi di sidebar lalu klik **Jalankan analisis**.")
        return
    st.success(f"Mode: **{res['mode']}** — {res['reason']}")
    if res["mode"] == "Clustering":
        render_clustering_auto(res["payload"])
    elif res["mode"] == "Association Rules":
        render_rules_auto(res["payload"], top_n)
    else:
        render_nb_auto(res["payload"], show_form)
    sheets, cells, stem = auto_package(res["mode"], res["payload"], name)
    download_section(stem, sheets, cells, "auto")


# ======================================================================
# Market Basket Analysis - Association Rule (FP-Growth / Apriori)
# ======================================================================
FP_ALGOS = ["FP-Growth", "Apriori"]
FMT_WIDE = "Wide: 1 kolom per item (0/1)"
FMT_LONG = "Long: kolom ID transaksi + kolom item"
FMT_LIST = "Satu kolom berisi daftar item (dipisah koma, dll.)"
MBA_FORMATS = [FMT_WIDE, FMT_LONG, FMT_LIST]
MAX_ITEMSETS = 150_000
TRUE_TEXT = {"1", "y", "yes", "ya", "true", "t"}


def to_bool_frame(df, cols):
    out = pd.DataFrame(index=df.index)
    for c in cols:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            out[c] = s.fillna(0) > 0
        else:
            out[c] = s.astype(str).str.strip().str.lower().isin(TRUE_TEXT)
    return out


def basket_long(df, tid, item):
    d = df[[tid, item]].dropna().copy()
    d[item] = d[item].astype(str).str.strip()
    d = d[d[item] != ""]
    return pd.crosstab(d[tid], d[item]).gt(0)


def basket_list(df, col, sep):
    d = df[col].dropna().astype(str).str.split(sep, regex=False).explode().str.strip()
    d = d[d != ""]
    return pd.crosstab(d.index.to_numpy(), d.to_numpy()).gt(0)


def build_basket_from_cfg(df, cfg):
    fmt = cfg["format"]
    if fmt == FMT_WIDE:
        basket = to_bool_frame(df, cfg["cols"])
    elif fmt == FMT_LONG:
        basket = basket_long(df, cfg["tid"], cfg["item"])
    else:
        basket = basket_list(df, cfg["col"], cfg["sep"])
    basket = basket.loc[basket.any(axis=1)]
    basket = basket.loc[:, basket.any(axis=0)]
    dropped = 0
    if basket.shape[1] > cfg["max_items"]:
        keep = basket.sum().sort_values(ascending=False, kind="stable").index[:cfg["max_items"]]
        dropped = basket.shape[1] - len(keep)
        basket = basket[keep]
    basket = basket.astype(bool)
    basket.columns = [str(c) for c in basket.columns]
    basket.columns.name = None
    basket.index.name = None
    return basket, dropped


def mine_itemsets(basket, algo, min_support, max_len):
    fn = fpgrowth if algo == "FP-Growth" else apriori
    t0 = time.perf_counter()
    freq = fn(basket, min_support=min_support, use_colnames=True, max_len=max_len)
    elapsed = time.perf_counter() - t0
    if len(freq) > MAX_ITEMSETS:
        raise ValueError(f"Frequent itemset terlalu banyak ({len(freq):,}). Naikkan min support "
                         "atau kecilkan panjang itemset maksimum.")
    return freq, elapsed


def make_rules(freq, n_tx, min_conf, min_lift):
    if freq.empty or (freq["itemsets"].apply(len) >= 2).sum() == 0:
        return pd.DataFrame()
    try:
        rules = association_rules(freq, num_itemsets=n_tx, metric="confidence", min_threshold=min_conf)
    except TypeError:
        rules = association_rules(freq, metric="confidence", min_threshold=min_conf)
    except ValueError:
        return pd.DataFrame()
    if rules.empty:
        return rules
    return rules[rules["lift"] >= min_lift].reset_index(drop=True)


def item_frequency(basket):
    f = basket.sum().sort_values(ascending=False, kind="stable")
    return pd.DataFrame({"Item": f.index, "Jumlah transaksi": f.to_numpy(),
                         "Support": (f.to_numpy() / len(basket)).round(4)})


def run_mba(df, cfg):
    basket, dropped = build_basket_from_cfg(df, cfg)
    if len(basket) < 2 or basket.shape[1] < 2:
        raise ValueError("Keranjang terlalu kecil: butuh minimal 2 transaksi dan 2 item. "
                         "Periksa pilihan format dan kolom di sidebar.")
    freq, elapsed = mine_itemsets(basket, cfg["algo"], cfg["min_support"], cfg["max_len"])
    rules = make_rules(freq, len(basket), cfg["min_conf"], cfg["min_lift"])
    return {"basket": basket, "freq": freq, "rules": rules, "elapsed": elapsed, "dropped": dropped,
            "n_tx": len(basket), "algo": cfg["algo"], "cfg": cfg, "items": item_frequency(basket)}


def compare_algos(basket, min_support, max_len):
    rows = []
    for algo in FP_ALGOS:
        freq, t = mine_itemsets(basket, algo, min_support, max_len)
        rows.append({"Algoritma": algo, "Waktu (detik)": round(t, 3), "Frequent itemset": len(freq)})
    return pd.DataFrame(rows)


def recommend(rules, chosen, top=10):
    chosen = set(chosen)
    if rules.empty or not chosen:
        return pd.DataFrame()
    ok = rules["antecedents"].apply(lambda a: a <= chosen) & rules["consequents"].apply(lambda c: not (c & chosen))
    m = rules[ok]
    if m.empty:
        return pd.DataFrame()
    rows = []
    for _, r in m.iterrows():
        for item in r["consequents"]:
            rows.append({"Rekomendasi": item, "Karena membeli": itemset_text(r["antecedents"]),
                         "confidence": r["confidence"], "lift": r["lift"], "support": r["support"]})
    out = pd.DataFrame(rows).sort_values(["lift", "confidence"], ascending=False)
    return out.drop_duplicates("Rekomendasi").head(top).round(4).reset_index(drop=True)


def rules_view(rules):
    cols = ["antecedents", "consequents", "antecedent support", "consequent support",
            "support", "confidence", "lift", "leverage", "conviction"]
    out = rules[[c for c in cols if c in rules.columns]].copy()
    out["antecedents"] = out["antecedents"].apply(itemset_text)
    out["consequents"] = out["consequents"].apply(itemset_text)
    return out.round(4)


def mba_sheets(r):
    cfg = r["cfg"]
    settings = {"Algoritma": r["algo"], "Format data": cfg["format"], "Min support": cfg["min_support"],
                "Min confidence": cfg["min_conf"], "Min lift": cfg["min_lift"],
                "Panjang itemset maksimum": cfg["max_len"], "Item maksimum": cfg["max_items"],
                "Jumlah transaksi": r["n_tx"], "Jumlah item": r["basket"].shape[1],
                "Waktu proses (detik)": round(r["elapsed"], 3)}
    freq = r["freq"].copy()
    if not freq.empty:
        freq["panjang"] = freq["itemsets"].apply(len)
        freq["itemsets"] = freq["itemsets"].apply(itemset_text)
    return {"Pengaturan": settings_frame(settings), "Rules": (rules_text(r["rules"]), False),
            "Frequent itemsets": (freq, False), "Frekuensi item": (r["items"], False)}


def notebook_cells_mba(source, r):
    cfg = r["cfg"]
    fn = "fpgrowth" if cfg["algo"] == "FP-Growth" else "apriori"
    imports = ["import numpy as np", "import pandas as pd", "import matplotlib.pyplot as plt",
               "from mlxtend.frequent_patterns import fpgrowth, apriori, association_rules"]
    cells = [base_cell(source, imports)]
    if cfg["format"] == FMT_WIDE:
        prep = [f"cols = {list(cfg['cols'])}",
                "basket = df[cols].apply(lambda s: s.fillna(0).gt(0) if pd.api.types.is_numeric_dtype(s) "
                "else s.astype(str).str.strip().str.lower().isin({'1', 'y', 'yes', 'ya', 'true', 't'}))"]
    elif cfg["format"] == FMT_LONG:
        prep = [f"tid, item = {cfg['tid']!r}, {cfg['item']!r}", "d = df[[tid, item]].dropna().copy()",
                "d[item] = d[item].astype(str).str.strip()", "d = d[d[item] != '']",
                "basket = pd.crosstab(d[tid], d[item]).gt(0)"]
    else:
        prep = [f"col, sep = {cfg['col']!r}, {cfg['sep']!r}",
                "d = df[col].dropna().astype(str).str.split(sep, regex=False).explode().str.strip()",
                "d = d[d != '']", "basket = pd.crosstab(d.index.to_numpy(), d.to_numpy()).gt(0)"]
    prep += ["basket = basket.loc[basket.any(axis=1)].astype(bool)",
             f"if basket.shape[1] > {cfg['max_items']}:",
             f"    basket = basket[basket.sum().sort_values(ascending=False).index[:{cfg['max_items']}]]",
             "print('transaksi x item:', basket.shape)"]
    cells.append("\n".join(prep))
    cells.append("\n".join([
        "top = basket.sum().sort_values(ascending=False).head(15)", "top[::-1].plot.barh(color='steelblue')",
        "plt.xlabel('jumlah transaksi'); plt.title('Item terlaris'); plt.show()"]))
    cells.append("\n".join([
        f"freq = {fn}(basket, min_support={cfg['min_support']}, use_colnames=True, max_len={cfg['max_len']})",
        "print('frequent itemset:', len(freq))", "freq.sort_values('support', ascending=False).head(15)"]))
    cells.append("\n".join([
        "try:",
        f"    rules = association_rules(freq, num_itemsets=len(basket), metric='confidence', min_threshold={cfg['min_conf']})",
        "except TypeError:  # mlxtend lama",
        f"    rules = association_rules(freq, metric='confidence', min_threshold={cfg['min_conf']})",
        f"rules = rules[rules['lift'] >= {cfg['min_lift']}].sort_values('lift', ascending=False)",
        "print('rules:', len(rules))",
        "rules[['antecedents', 'consequents', 'support', 'confidence', 'lift', 'leverage', 'conviction']].head(20)"]))
    cells.append("\n".join([
        "plt.scatter(rules['support'], rules['confidence'], c=rules['lift'], cmap='viridis')",
        "plt.colorbar(label='lift'); plt.xlabel('support'); plt.ylabel('confidence')",
        "plt.title('Support vs Confidence'); plt.show()"]))
    cells.append("\n".join([
        "# Rekomendasi: item apa yang cocok ditawarkan jika keranjang berisi item tertentu?",
        "keranjang = set(basket.columns[:1])  # ganti dengan item pilihan Anda",
        "cocok = rules[rules['antecedents'].apply(lambda a: a <= keranjang) & "
        "rules['consequents'].apply(lambda c: not (c & keranjang))]",
        "cocok[['antecedents', 'consequents', 'confidence', 'lift']].head(10)"]))
    return cells


def draw_lift_heatmap(rules, top_items=12):
    single = rules[(rules["antecedents"].apply(len) == 1) & (rules["consequents"].apply(len) == 1)]
    if single.empty:
        return False
    d = pd.DataFrame({"a": single["antecedents"].apply(lambda x: str(next(iter(x)))),
                      "c": single["consequents"].apply(lambda x: str(next(iter(x)))),
                      "lift": single["lift"]})
    mat = d.pivot_table(index="a", columns="c", values="lift")
    mat = mat.loc[mat.notna().sum(axis=1).sort_values(ascending=False).head(top_items).index,
                  mat.notna().sum(axis=0).sort_values(ascending=False).head(top_items).index]
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(mat.to_numpy(float), cmap="YlOrRd")
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=60, ha="right")
    ax.set_yticks(range(mat.shape[0]), mat.index)
    fig.colorbar(im, ax=ax, label="lift")
    ax.set(title="Lift antar item (rule 1 → 1)", xlabel="consequent", ylabel="antecedent")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    return True


def show_mba_results(r):
    basket, freq, rules = r["basket"], r["freq"], r["rules"]
    c = st.columns(5)
    c[0].metric("Transaksi", f"{r['n_tx']:,}")
    c[1].metric("Item unik", basket.shape[1])
    c[2].metric("Frequent itemset", f"{len(freq):,}")
    c[3].metric("Rules", f"{len(rules):,}")
    c[4].metric(f"Waktu {r['algo']}", f"{r['elapsed']:.2f} dtk")
    if r["dropped"]:
        st.caption(f"{r['dropped']} item paling jarang dibuang agar proses ringan "
                   f"(hanya {r['cfg']['max_items']} item terlaris dipakai).")
    t1, t2, t3, t4, t5 = st.tabs(["📦 Profil keranjang", "🧩 Frequent itemset", "🔗 Association rules",
                                  "🎁 Rekomendasi", "⚖️ FP-Growth vs Apriori"])

    with t1:
        sizes = basket.sum(axis=1)
        st.write(f"Rata-rata **{sizes.mean():.2f}** item per transaksi (median {sizes.median():.0f}, "
                 f"maksimum {sizes.max()}).")
        left, right = st.columns(2)
        with left:
            top = r["items"].head(15)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.barh(top["Item"].astype(str)[::-1], top["Jumlah transaksi"][::-1], color="steelblue")
            ax.set(title="15 item terlaris", xlabel="jumlah transaksi")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with right:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.hist(sizes, bins=range(1, int(sizes.max()) + 2), color="seagreen", align="left", rwidth=0.9)
            ax.set(title="Distribusi ukuran keranjang", xlabel="item per transaksi", ylabel="transaksi")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        st.dataframe(r["items"], width="stretch", hide_index=True)

    with t2:
        if freq.empty:
            st.warning("Tidak ada frequent itemset. Turunkan min support di sidebar.")
        else:
            f = freq.copy()
            f["panjang"] = f["itemsets"].apply(len)
            min_len = st.slider("Panjang itemset minimum", 1, int(f["panjang"].max()), 1, key="mba_minlen")
            f = f[f["panjang"] >= min_len].sort_values("support", ascending=False)
            f["jumlah transaksi"] = (f["support"] * r["n_tx"]).round().astype(int)
            f["itemsets"] = f["itemsets"].apply(itemset_text)
            st.caption(f"{len(f):,} itemset ditampilkan (maks. 500 baris teratas).")
            st.dataframe(f.head(500).round(4), width="stretch", hide_index=True)

    with t3:
        if rules.empty:
            st.warning("Tidak ada rule yang lolos ambang. Turunkan min support / confidence / lift di sidebar.")
        else:
            a, b, d = st.columns(3)
            sort_by = a.selectbox("Urutkan berdasarkan", ["lift", "confidence", "support", "leverage", "conviction"],
                                  key="mba_sort")
            top_n = b.slider("Jumlah rule ditampilkan", 5, 100, 20, key="mba_topn")
            items = sorted({i for s in rules["antecedents"] for i in s} | {i for s in rules["consequents"] for i in s})
            sel = set(d.multiselect("Hanya rule yang memuat item", items, key="mba_filter"))
            view = rules.copy()
            if sel:
                view = view[view["antecedents"].apply(lambda s: bool(s & sel))
                            | view["consequents"].apply(lambda s: bool(s & sel))]
            view = view.sort_values(sort_by, ascending=False).head(top_n)
            if view.empty:
                st.info("Tidak ada rule untuk filter ini.")
            else:
                st.markdown("**Ringkasan temuan**")
                for _, x in view.head(5).iterrows():
                    st.markdown(f"- Jika membeli **{itemset_text(x['antecedents'])}**, maka "
                                f"**{itemset_text(x['consequents'])}** juga dibeli pada {x['confidence'] * 100:.1f}% "
                                f"kasus (lift {x['lift']:.2f}; muncul di {x['support'] * 100:.1f}% transaksi).")
                st.dataframe(rules_view(view), width="stretch", hide_index=True)
                st.caption("Lift > 1: kedua sisi saling menguatkan. Lift ≈ 1: tidak berhubungan. "
                           "Lift < 1: saling menggantikan.")
                left, right = st.columns(2)
                with left:
                    fig, ax = plt.subplots(figsize=(6, 4))
                    sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis", s=30)
                    fig.colorbar(sc, ax=ax, label="lift")
                    ax.set(title="Support vs Confidence", xlabel="support", ylabel="confidence")
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                with right:
                    bar = view.head(10)
                    labels = [f"{itemset_text(x)} → {itemset_text(y)}"[:48]
                              for x, y in zip(bar["antecedents"], bar["consequents"])]
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.barh(labels[::-1], bar[sort_by].to_numpy()[::-1], color="tomato")
                    ax.set(title=f"10 rule teratas ({sort_by})", xlabel=sort_by)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                draw_lift_heatmap(rules)

    with t4:
        if rules.empty:
            st.info("Rekomendasi membutuhkan minimal satu rule.")
        else:
            st.caption("Pilih item yang sudah ada di keranjang pelanggan untuk melihat item yang layak ditawarkan.")
            chosen = st.multiselect("Isi keranjang", list(basket.columns), key="mba_cart")
            if chosen:
                rec = recommend(rules, chosen)
                if rec.empty:
                    st.info("Belum ada rule yang cocok untuk kombinasi item ini.")
                else:
                    st.dataframe(rec, width="stretch", hide_index=True)

    with t5:
        st.write("Kedua algoritma menghasilkan frequent itemset yang **sama**; yang berbeda hanya cara mencarinya. "
                 "FP-Growth memampatkan transaksi ke dalam pohon FP-tree tanpa membuat kandidat itemset, sehingga "
                 "secara teori unggul untuk itemset panjang, support sangat rendah, atau banyak item. Pada "
                 "implementasi mlxtend, Apriori bisa lebih cepat bila itemset pendek dan item tidak banyak, jadi "
                 "ukur langsung pada data Anda.")
        if st.button("Bandingkan pada data ini", key="mba_cmp_btn"):
            cfg = r["cfg"]
            with st.spinner("Menjalankan FP-Growth dan Apriori..."):
                st.session_state["mba_cmp"] = compare_algos(basket, cfg["min_support"], cfg["max_len"])
        if "mba_cmp" in st.session_state:
            st.dataframe(st.session_state["mba_cmp"], hide_index=True, width="stretch")


def guess_col(df, keywords, fallback=0):
    cols = list(df.columns)
    for c in cols:
        if any(k in str(c).lower() for k in keywords):
            return cols.index(c)
    return min(fallback, len(cols) - 1)


def page_mba(df, name):
    st.title("🛒 Market Basket Analysis")
    st.caption("Temukan item yang sering dibeli bersamaan dengan Association Rule. Alur: 1) pilih format data → "
               "2) atur algoritma & ambang → 3) jalankan → 4) baca rule, rekomendasi, dan unduh hasil.")
    default_fmt = 0 if is_basket(df) else 1
    fmt = st.sidebar.selectbox("Format data transaksi", MBA_FORMATS, index=default_fmt)
    cfg = {"format": fmt}
    skip = set(id_like(df))
    if fmt == FMT_WIDE:
        binary = [c for c in df.columns if c not in skip and set(df[c].dropna().unique()) <= {0, 1, True, False}]
        cfg["cols"] = st.sidebar.multiselect("Kolom item", [c for c in df.columns if c not in skip], default=binary)
        if len(cfg["cols"]) < 2:
            st.warning("Pilih minimal dua kolom item di sidebar.")
            return
    elif fmt == FMT_LONG:
        cfg["tid"] = st.sidebar.selectbox("Kolom ID transaksi", list(df.columns),
                                          index=guess_col(df, ["trans", "invoice", "order", "bill", "nota", "struk", "id"]))
        cfg["item"] = st.sidebar.selectbox("Kolom item / produk", list(df.columns),
                                           index=guess_col(df, ["item", "produk", "product", "barang", "menu", "desc", "nama"], 1))
        if cfg["tid"] == cfg["item"]:
            st.warning("Kolom ID transaksi dan kolom item harus berbeda.")
            return
    else:
        text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        if not text_cols:
            st.warning("Tidak ada kolom teks untuk dijadikan daftar item.")
            return
        cfg["col"] = st.sidebar.selectbox("Kolom daftar item", text_cols)
        cfg["sep"] = st.sidebar.text_input("Pemisah item", value=",") or ","
    cfg["algo"] = st.sidebar.selectbox("Algoritma", FP_ALGOS, help="FP-Growth: cepat, tanpa kandidat. Apriori: klasik.")
    cfg["min_support"] = st.sidebar.number_input("Min support", min_value=0.001, max_value=1.0, value=0.05,
                                                 step=0.01, format="%.3f")
    cfg["min_conf"] = st.sidebar.number_input("Min confidence", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
    cfg["min_lift"] = st.sidebar.number_input("Min lift", min_value=0.0, value=1.0, step=0.1)
    cfg["max_len"] = st.sidebar.slider("Panjang itemset maksimum", 2, 6, 3)
    cfg["max_items"] = st.sidebar.slider("Jumlah item terlaris yang dipakai", 20, 500, 150, step=10)
    run = st.sidebar.button("▶ Jalankan analisis", type="primary", key="mba_run")

    if run:
        try:
            with st.spinner(f"Menjalankan {cfg['algo']}..."):
                res = run_mba(df, cfg)
        except Exception as e:
            st.error(str(e))
            return
        st.session_state.pop("mba_cmp", None)
        st.session_state["mba"] = {"key": (name, df.shape), "result": res}

    state = st.session_state.get("mba")
    if not state or state["key"] != (name, df.shape):
        with st.expander("Pratinjau data", expanded=True):
            st.write(f"{df.shape[0]:,} baris × {df.shape[1]} kolom")
            st.dataframe(df.head(20), width="stretch")
        st.info("Atur opsi di sidebar lalu klik **Jalankan analisis**.")
        return
    res = state["result"]
    st.success(f"Algoritma **{res['algo']}** · min support {res['cfg']['min_support']} · "
               f"min confidence {res['cfg']['min_conf']} · min lift {res['cfg']['min_lift']}")
    show_mba_results(res)
    download_section("hasil_market_basket", mba_sheets(res), notebook_cells_mba(name, res), "mba")


# ======================================================================
# Exploratory Data Analysis (EDA)
# ======================================================================
NO_COLOR = "(tidak ada)"


def eda_types(df):
    num = [c for c in df.columns
           if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    return num, [c for c in df.columns if c not in num]


def iqr_bounds(s):
    s = s.dropna()
    if s.empty:
        return np.nan, np.nan
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def overview_table(df):
    n, ids, rows = len(df), set(id_like(df)), []
    for c in df.columns:
        s = df[c]
        u, miss = s.nunique(), int(s.isna().sum())
        notes = []
        if c in ids:
            notes.append("mirip ID")
        if u <= 1:
            notes.append("konstan")
        if not pd.api.types.is_numeric_dtype(s) and u > 50:
            notes.append("kardinalitas tinggi")
        if miss / n > 0.3:
            notes.append("banyak kosong")
        first = s.dropna()
        rows.append({"Kolom": c, "Tipe": str(s.dtype), "Terisi": n - miss, "Kosong": miss,
                     "Kosong (%)": round(miss / n * 100, 2), "Unik": u,
                     "Contoh": str(first.iloc[0])[:30] if len(first) else "-", "Catatan": ", ".join(notes)})
    return pd.DataFrame(rows)


def numeric_summary(df, num):
    rows = []
    for c in num:
        s = df[c].dropna()
        if s.empty:
            continue
        lo, hi = iqr_bounds(s)
        out = int(((s < lo) | (s > hi)).sum())
        rows.append({"Kolom": c, "Rata-rata": s.mean(), "Std": s.std(), "Min": s.min(), "Q1": s.quantile(0.25),
                     "Median": s.median(), "Q3": s.quantile(0.75), "Maks": s.max(), "Skewness": s.skew(),
                     "Kurtosis": s.kurt(), "Outlier (IQR)": out, "Outlier (%)": out / len(s) * 100,
                     "Kosong": int(df[c].isna().sum())})
    return pd.DataFrame(rows).round(3)


def categorical_summary(df, cat):
    rows = []
    for c in cat:
        vc = df[c].value_counts()
        n = int(vc.sum())
        rows.append({"Kolom": c, "Unik": int(df[c].nunique()), "Modus": str(vc.index[0]) if n else "-",
                     "Frekuensi modus": int(vc.iloc[0]) if n else 0,
                     "Modus (%)": round(vc.iloc[0] / n * 100, 2) if n else 0.0,
                     "Kosong": int(df[c].isna().sum())})
    return pd.DataFrame(rows)


def corr_pairs(corr, top=15):
    if corr.shape[0] < 2:
        return pd.DataFrame()
    m = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1))
    pairs = m.stack().dropna().rename("Korelasi").reset_index()
    pairs.columns = ["Variabel 1", "Variabel 2", "Korelasi"]
    order = pairs["Korelasi"].abs().sort_values(ascending=False).index
    return pairs.loc[order].head(top).round(3).reset_index(drop=True)


def cramers_v(a, b):
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    t = pd.crosstab(d["a"], d["b"])
    if t.shape[0] < 2 or t.shape[1] < 2:
        return np.nan, np.nan
    chi2, p, _, _ = chi2_contingency(t, correction=False)
    n = t.to_numpy().sum()
    r, k = t.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    denom = min(kc - 1, rc - 1)
    return (np.sqrt(phi2 / denom) if denom > 0 else np.nan), p


def cramers_matrix(df, cols):
    mat = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            v, _ = cramers_v(df[a], df[b])
            mat.loc[a, b] = mat.loc[b, a] = v
    return mat


def eda_findings(df):
    n, out = len(df), []
    miss = (df.isna().mean() * 100)
    miss = miss[miss > 0].sort_values(ascending=False)
    if len(miss):
        out.append(f"{len(miss)} kolom memiliki data kosong; terbanyak: "
                   + ", ".join(f"**{c}** ({v:.1f}%)" for c, v in miss.head(3).items()) + ".")
    else:
        out.append("Tidak ada data kosong.")
    dup = int(df.duplicated().sum())
    out.append(f"Ada **{dup:,}** baris duplikat ({dup / n * 100:.1f}%)." if dup else "Tidak ada baris duplikat.")
    const = [c for c in df.columns if df[c].nunique() <= 1]
    if const:
        out.append("Kolom konstan (tidak informatif): " + ", ".join(f"**{c}**" for c in const) + ".")
    ids = id_like(df)
    if ids:
        out.append("Kolom mirip ID (sebaiknya tidak dipakai sebagai fitur): " + ", ".join(f"**{c}**" for c in ids) + ".")
    num, _ = eda_types(df)
    use = [c for c in num if c not in ids and c not in const]
    skewed = [c for c in use if abs(df[c].skew()) > 1]
    if skewed:
        out.append("Distribusi miring (|skewness| > 1): " + ", ".join(f"**{c}**" for c in skewed[:6])
                   + ". Pertimbangkan transformasi log.")
    heavy = []
    for c in use:
        s = df[c].dropna()
        lo, hi = iqr_bounds(s)
        pct = ((s < lo) | (s > hi)).mean() * 100 if len(s) else 0
        if pct > 5:
            heavy.append(f"**{c}** ({pct:.1f}%)")
    if heavy:
        out.append("Outlier IQR > 5%: " + ", ".join(heavy[:6]) + ".")
    if len(use) >= 2:
        hi_pairs = corr_pairs(df[use].corr(), top=200)
        hi_pairs = hi_pairs[hi_pairs["Korelasi"].abs() >= 0.8]
        if len(hi_pairs):
            out.append("Korelasi tinggi (|r| ≥ 0.8): " + ", ".join(
                f"**{a}** ~ **{b}** ({r:+.2f})" for a, b, r in hi_pairs.head(4).itertuples(index=False))
                + ". Waspadai multikolinearitas.")
    return out


def eda_cached(key, fn):
    store = st.session_state.setdefault("eda_cache", {})
    if key not in store:
        store[key] = fn()
    return store[key]


def draw_heatmap(mat, title, cmap="coolwarm", vmin=None, vmax=None, fmt="{:.2f}"):
    r, c = mat.shape
    fig, ax = plt.subplots(figsize=(min(11, max(5, 0.7 * c + 2.5)), min(9, max(4, 0.6 * r + 2))))
    im = ax.imshow(mat.to_numpy(float), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(c), [str(x) for x in mat.columns], rotation=60, ha="right")
    ax.set_yticks(range(r), [str(x) for x in mat.index])
    if r <= 15 and c <= 15:
        for i in range(r):
            for j in range(c):
                v = mat.iat[i, j]
                if pd.notna(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def draw_hist_grid(df, cols, bins=30):
    cols = cols[:12]
    nrow = -(-len(cols) // 3)
    fig, axes = plt.subplots(nrow, 3, figsize=(11, 2.8 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, cols):
        ax.hist(df[c].dropna(), bins=bins, color="steelblue")
        ax.set_title(str(c), fontsize=9)
    for ax in axes[len(cols):]:
        ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def eda_sheets(df, num, cat, findings):
    sheets = {"Ringkasan kolom": (overview_table(df), False),
              "Temuan": (pd.DataFrame({"Temuan": [f.replace("**", "") for f in findings]}), False)}
    ns = numeric_summary(df, num)
    if not ns.empty:
        sheets["Statistik numerik"] = (ns, False)
    if cat:
        sheets["Ringkasan kategorik"] = (categorical_summary(df, cat), False)
    ids = set(id_like(df))
    use = [c for c in num if c not in ids and df[c].nunique() > 1]
    if len(use) >= 2:
        sheets["Korelasi Pearson"] = (df[use].corr().round(4), True)
    return sheets


def notebook_cells_eda(source):
    imports = ["import numpy as np", "import pandas as pd", "import matplotlib.pyplot as plt"]
    return [
        base_cell(source, imports),
        "\n".join(["print('baris x kolom:', df.shape)", "print('baris duplikat:', df.duplicated().sum())",
                   "df.info()", "df.describe(include='all').T"]),
        "\n".join(["miss = df.isna().mean().mul(100).sort_values(ascending=False)", "miss = miss[miss > 0]",
                   "if len(miss):", "    miss[::-1].plot.barh(color='tomato')",
                   "    plt.xlabel('% kosong'); plt.title('Data kosong per kolom'); plt.show()",
                   "else:", "    print('Tidak ada data kosong')"]),
        "\n".join(["num = df.select_dtypes('number').columns.tolist()",
                   "df[num].hist(bins=30, figsize=(12, 3 * ((len(num) + 2) // 3)), color='steelblue')",
                   "plt.tight_layout(); plt.show()",
                   "q1, q3 = df[num].quantile(.25), df[num].quantile(.75)", "iqr = q3 - q1",
                   "((df[num] < q1 - 1.5 * iqr) | (df[num] > q3 + 1.5 * iqr)).sum().rename('outlier (IQR)')"]),
        "\n".join(["cat = df.select_dtypes(exclude='number').columns.tolist()",
                   "for c in cat[:6]:", "    if df[c].nunique() <= 30:",
                   "        df[c].value_counts().head(10)[::-1].plot.barh(color='seagreen')",
                   "        plt.title(c); plt.xlabel('jumlah'); plt.show()"]),
        "\n".join(["corr = df[num].corr()", "fig, ax = plt.subplots(figsize=(7, 6))",
                   "im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)",
                   "ax.set_xticks(range(len(num)), num, rotation=60, ha='right'); ax.set_yticks(range(len(num)), num)",
                   "fig.colorbar(im); plt.title('Korelasi Pearson'); plt.tight_layout(); plt.show()"]),
    ]


def page_eda(df, name):
    st.title("📊 Exploratory Data Analysis (EDA)")
    st.caption("Kenali data sebelum dianalisis: ringkasan, kualitas data, distribusi, korelasi, dan hubungan antar variabel.")
    if df.empty:
        st.error("Data kosong.")
        return
    num, cat = eda_types(df)
    ids = set(id_like(df))
    num_v = [c for c in num if c not in ids and df[c].nunique() > 1]
    cat_v = [c for c in cat if c not in ids and 2 <= df[c].nunique() <= 30]
    key = (name, df.shape)
    findings = eda_cached(key + ("find",), lambda: eda_findings(df))
    tabs = st.tabs(["📋 Ringkasan", "🕳️ Kualitas data", "🔢 Numerik", "🔤 Kategorik", "🔗 Korelasi", "⚔️ Antar variabel"])

    with tabs[0]:
        c = st.columns(6)
        c[0].metric("Baris", f"{len(df):,}")
        c[1].metric("Kolom", df.shape[1])
        c[2].metric("Numerik", len(num))
        c[3].metric("Kategorik", len(cat))
        c[4].metric("Baris duplikat", f"{int(df.duplicated().sum()):,}")
        c[5].metric("Sel kosong", f"{df.isna().to_numpy().mean() * 100:.1f}%")
        st.markdown("**Temuan otomatis**")
        for f in findings:
            st.markdown(f"- {f}")
        st.markdown("**Ringkasan kolom**")
        st.dataframe(overview_table(df), width="stretch", hide_index=True)
        st.markdown("**Pratinjau data**")
        st.dataframe(df.head(20), width="stretch")

    with tabs[1]:
        miss = (df.isna().mean() * 100)
        miss = miss[miss > 0].sort_values(ascending=False)
        if miss.empty:
            st.success("Tidak ada data kosong.")
        else:
            fig, ax = plt.subplots(figsize=(7, max(2.5, 0.35 * len(miss) + 1)))
            ax.barh([str(i) for i in miss.index[::-1]], miss.to_numpy()[::-1], color="tomato")
            ax.set(title="Persentase data kosong per kolom", xlabel="% kosong")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            with st.expander("Pola data kosong (sampel baris)"):
                cols = list(miss.index[:30])
                samp = df[cols].sample(min(300, len(df)), random_state=SEED).sort_index()
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.imshow(samp.isna().to_numpy(), aspect="auto", cmap="Greys", interpolation="nearest")
                ax.set_xticks(range(len(cols)), [str(x) for x in cols], rotation=60, ha="right")
                ax.set(title="Hitam = kosong", ylabel="baris (sampel)")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
        dup = int(df.duplicated().sum())
        st.markdown(f"**Duplikat:** {dup:,} baris")
        if dup:
            with st.expander("Lihat baris duplikat"):
                st.dataframe(df[df.duplicated(keep=False)].head(50), width="stretch")
        const = [c for c in df.columns if df[c].nunique() <= 1]
        st.markdown("**Kolom konstan:** " + (", ".join(const) if const else "tidak ada"))
        st.markdown("**Kolom mirip ID:** " + (", ".join(ids) if ids else "tidak ada"))

    with tabs[2]:
        if not num:
            st.info("Tidak ada kolom numerik.")
        else:
            summary = numeric_summary(df, num)
            st.dataframe(summary, width="stretch", hide_index=True)
            st.caption("Skewness > 1 atau < -1: distribusi miring. Outlier dihitung dengan aturan IQR (1,5 × IQR).")
            col = st.selectbox("Pilih kolom numerik", num, key="eda_numcol")
            bins = st.slider("Jumlah bin", 5, 100, 30, key="eda_bins")
            s = df[col].dropna()
            left, right = st.columns(2)
            with left:
                fig, ax = plt.subplots(figsize=(5, 3.6))
                ax.hist(s, bins=bins, color="steelblue")
                ax.axvline(s.mean(), color="tomato", ls="--", label="rata-rata")
                ax.axvline(s.median(), color="seagreen", ls="--", label="median")
                ax.set(title=f"Histogram {col}", xlabel=str(col), ylabel="frekuensi")
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            with right:
                fig, ax = plt.subplots(figsize=(5, 3.6))
                ax.boxplot(s, showfliers=True)
                ax.set(title=f"Boxplot {col}", ylabel=str(col))
                ax.set_xticks([])
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            lo, hi = iqr_bounds(s)
            mask = (df[col] < lo) | (df[col] > hi)
            st.write(f"Batas outlier IQR: **{lo:.3f}** sampai **{hi:.3f}** · outlier: **{int(mask.sum()):,}** baris")
            if mask.any():
                with st.expander("Lihat baris outlier"):
                    st.dataframe(df[mask].head(50), width="stretch")
            if st.checkbox("Tampilkan histogram semua kolom numerik (maks. 12)", key="eda_histall"):
                draw_hist_grid(df, num, bins)

    with tabs[3]:
        if not cat:
            st.info("Tidak ada kolom kategorik.")
        else:
            st.dataframe(categorical_summary(df, cat), width="stretch", hide_index=True)
            col = st.selectbox("Pilih kolom kategorik", cat, key="eda_catcol")
            top_n = st.slider("Jumlah kategori ditampilkan", 5, 30, 10, key="eda_topn")
            vc = df[col].value_counts()
            if vc.empty:
                st.info("Kolom ini kosong.")
            else:
                shown = vc.head(top_n)
                fig, ax = plt.subplots(figsize=(7, max(2.5, 0.35 * len(shown) + 1)))
                ax.barh([str(i) for i in shown.index[::-1]], shown.to_numpy()[::-1], color="seagreen")
                ax.set(title=f"{col}: {len(shown)} kategori teratas", xlabel="jumlah")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                tbl = pd.DataFrame({"Kategori": shown.index.astype(str), "Jumlah": shown.to_numpy(),
                                    "Persen (%)": (shown.to_numpy() / vc.sum() * 100).round(2)})
                st.dataframe(tbl, width="stretch", hide_index=True)
                if len(vc) > top_n:
                    st.caption(f"{len(vc) - top_n} kategori lain tidak ditampilkan.")

    with tabs[4]:
        if len(num_v) < 2:
            st.info("Butuh minimal dua kolom numerik (non-ID, tidak konstan) untuk korelasi.")
        else:
            method = st.radio("Metode korelasi", ["pearson", "spearman"], horizontal=True, key="eda_method",
                              help="Pearson: hubungan linear. Spearman: hubungan monoton, tahan outlier.")
            corr = eda_cached(key + ("corr", method), lambda: df[num_v].corr(method=method))
            draw_heatmap(corr, f"Korelasi {method.capitalize()}", vmin=-1, vmax=1)
            pairs = corr_pairs(corr)
            st.markdown("**Pasangan dengan korelasi terkuat**")
            st.dataframe(pairs, width="stretch", hide_index=True)
            st.caption("Kolom ID dan kolom konstan tidak diikutkan. Korelasi tidak membuktikan sebab-akibat.")
        if len(cat_v) >= 2:
            st.divider()
            if st.checkbox("Hitung asosiasi kategorik (Cramér's V)", key="eda_cramer"):
                cols = cat_v[:12]
                with st.spinner("Menghitung Cramér's V..."):
                    cm = eda_cached(key + ("cramer",), lambda: cramers_matrix(df, cols))
                draw_heatmap(cm, "Cramér's V (0 = tidak berhubungan, 1 = sangat kuat)", cmap="YlOrRd", vmin=0, vmax=1)
                st.caption("Maksimal 12 kolom kategorik (≤ 30 kategori) yang dipakai.")

    with tabs[5]:
        modes = []
        if len(num_v) >= 2:
            modes.append("Numerik vs Numerik")
        if num_v and cat_v:
            modes.append("Numerik vs Kategorik")
        if len(cat_v) >= 2:
            modes.append("Kategorik vs Kategorik")
        if not modes:
            st.info("Kolom yang cocok tidak cukup untuk analisis dua variabel.")
        else:
            mode = st.radio("Jenis hubungan", modes, horizontal=True, key="eda_bimode")
            if mode == "Numerik vs Numerik":
                a, b, c = st.columns(3)
                x = a.selectbox("Sumbu X", num_v, key="eda_x")
                y = b.selectbox("Sumbu Y", num_v, index=1, key="eda_y")
                hue_opts = [NO_COLOR] + [k for k in cat_v if df[k].nunique() <= 10]
                hue = c.selectbox("Warna menurut", hue_opts, key="eda_hue")
                d = df[[x, y] + ([hue] if hue != NO_COLOR else [])].dropna()
                if len(d) < 3:
                    st.info("Data valid terlalu sedikit.")
                else:
                    samp = d.sample(min(5000, len(d)), random_state=SEED)
                    fig, ax = plt.subplots(figsize=(7, 4.5))
                    if hue == NO_COLOR:
                        ax.scatter(samp[x], samp[y], s=10, alpha=0.5)
                    else:
                        for g, part in samp.groupby(hue):
                            ax.scatter(part[x], part[y], s=10, alpha=0.6, label=str(g))
                        ax.legend(title=str(hue), fontsize=8)
                    if x != y and d[x].nunique() > 1:
                        k, m0 = np.polyfit(d[x], d[y], 1)
                        xs = np.array([d[x].min(), d[x].max()])
                        ax.plot(xs, k * xs + m0, color="black", lw=1.5, ls="--")
                    ax.set(title=f"{y} vs {x}", xlabel=str(x), ylabel=str(y))
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                    if len(d) > 5000:
                        st.caption("Titik digambar dari sampel acak 5.000 baris; korelasi memakai seluruh data.")
                    st.write(f"Pearson **{d[x].corr(d[y]):+.3f}** · Spearman **{d[x].corr(d[y], method='spearman'):+.3f}** "
                             f"(n = {len(d):,})")
            elif mode == "Numerik vs Kategorik":
                a, b = st.columns(2)
                nv = a.selectbox("Kolom numerik", num_v, key="eda_bn")
                cv = b.selectbox("Kolom kategorik", cat_v, key="eda_bc")
                d = df[[nv, cv]].dropna()
                top = d[cv].value_counts().head(10).index
                d = d[d[cv].isin(top)]
                groups = [d.loc[d[cv] == g, nv].to_numpy() for g in top]
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.boxplot(groups)
                ax.set_xticks(range(1, len(top) + 1), [str(g) for g in top], rotation=45, ha="right")
                ax.set(title=f"{nv} menurut {cv}", ylabel=str(nv))
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                stats = d.groupby(cv)[nv].agg(["count", "mean", "median", "std", "min", "max"]).round(3)
                st.dataframe(stats.loc[[g for g in top if g in stats.index]], width="stretch")
                if df[cv].nunique() > 10:
                    st.caption("Hanya 10 kategori terbanyak yang ditampilkan.")
            else:
                a, b = st.columns(2)
                r_col = a.selectbox("Kolom baris", cat_v, key="eda_cr")
                c_col = b.selectbox("Kolom kolom", cat_v, index=1, key="eda_cc")
                if r_col == c_col:
                    st.info("Pilih dua kolom yang berbeda.")
                else:
                    d = df[[r_col, c_col]].dropna()
                    ct = pd.crosstab(d[r_col], d[c_col])
                    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).head(12).index,
                                ct.sum(axis=0).sort_values(ascending=False).head(12).index]
                    draw_heatmap(ct.div(ct.sum(axis=1), axis=0).fillna(0) * 100, f"Persen baris: {r_col} × {c_col}",
                                 cmap="Blues", fmt="{:.0f}")
                    v, p = cramers_v(d[r_col], d[c_col])
                    st.write(f"Cramér's V **{v:.3f}** · p-value chi-square **{p:.4g}**" if pd.notna(v)
                             else "Cramér's V tidak dapat dihitung.")
                    st.dataframe(ct, width="stretch")
    sheets = eda_sheets(df, num, cat, findings)
    download_section("hasil_eda", sheets, notebook_cells_eda(name), "eda")


def main():
    st.set_page_config(page_title="Data Mining Toolkit", page_icon="🎯", layout="wide")
    page = st.sidebar.radio("Halaman", ["📊 EDA", "🎯 Clustering + Elbow", "🛒 Market Basket (FP-Growth)", "🔎 Analisis Otomatis"])
    st.sidebar.divider()
    df, name = sidebar_data("Data & algoritma" if page.startswith(("📊", "🎯", "🛒")) else "Data & analisis")
    if df is None:
        st.title("Data Mining Toolkit")
        st.info("Upload file (CSV, TXT, XLSX, XLS) atau masukkan URL di sidebar untuk memulai.")
        return
    if page.startswith("📊"):
        page_eda(df, name)
    elif page.startswith("🎯"):
        page_clustering(df, name)
    elif page.startswith("🛒"):
        page_mba(df, name)
    else:
        page_auto(df, name)


if __name__ == "__main__":
    main()
