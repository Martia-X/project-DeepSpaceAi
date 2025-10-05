from pathlib import Path
import numpy as np, pandas as pd, json
from collections import Counter
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from joblib import dump
import matplotlib.pyplot as plt

READY = Path("out/train_ready.csv")
OUT   = Path("out"); OUT.mkdir(parents=True, exist_ok=True)

if not READY.exists():
    raise SystemExit("❌ out/train_ready.csv پیدا نشد.")

df = pd.read_csv(READY, low_memory=False)
print(f"✅ loaded {READY}  shape={df.shape}")

if "__label_text__" not in df.columns:
    raise SystemExit("❌ ستون __label_text__ در فایل نیست.")

y = (df["__label_text__"].astype(str).str.upper().str.strip()
     .replace({"FALSE POSITIVE":0, "CANDIDATE":1, "CONFIRMED":2})
     .astype(int).values)

IGNORE = {"host_key","host_id_unified","source","__label_text__"}
X = df[[c for c in df.columns if c not in IGNORE]].apply(pd.to_numeric, errors="coerce")

if "source" in df.columns:
    X["source_code"] = df["source"].astype(str).str.upper().astype("category").cat.codes

q1,q9 = X.quantile(0.01), X.quantile(0.99)
X = X.clip(q1,q9,axis=1)

cnt = Counter(y); n=len(y); k=len(cnt)
base_w = {c: n/(k*cnt[c]) for c in cnt}
boost  = {0:1.0, 1:1.9, 2:1.2}     
cls_w  = {c: base_w[c]*boost[c] for c in cnt}
w = np.array([cls_w[int(t)] for t in y])

print("⚖️ class counts:", dict(cnt))
print("🧪 features used:", X.shape[1])

pre_tree = Pipeline([("imp", SimpleImputer(strategy="median"))])
pre_nn   = Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler())])

HGB = HistGradientBoostingClassifier(
    learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=10,
    max_iter=1000, validation_fraction=0.12, n_iter_no_change=40,
    early_stopping=True, random_state=42
)
ETR = ExtraTreesClassifier(
    n_estimators=1200, max_depth=None, min_samples_leaf=1,
    max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=42
)
MLP = MLPClassifier(
    hidden_layer_sizes=(256,128), activation="relu", alpha=1e-4,
    learning_rate_init=5e-4, batch_size=256, max_iter=700,
    early_stopping=True, n_iter_no_change=25, random_state=42, verbose=False
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros((len(y),3), float)
fold = 0
for tr,va in skf.split(X,y):
    fold += 1
    Xtr, Xva = X.iloc[tr], X.iloc[va]
    ytr, yva = y[tr], y[va]
    wtr = w[tr]

    Xtr_t = pre_tree.fit_transform(Xtr); Xva_t = pre_tree.transform(Xva)
    Xtr_n = pre_nn.fit_transform(Xtr);   Xva_n = pre_nn.transform(Xva)

    hgb = HGB.fit(Xtr_t, ytr, sample_weight=wtr)
    etr = ETR.fit(Xtr_t, ytr)
    mlp = MLP.fit(Xtr_n, ytr)

    P = 0.60*hgb.predict_proba(Xva_t) + 0.25*etr.predict_proba(Xva_t) + 0.15*mlp.predict_proba(Xva_n)

    P[:,1] *= 1.15   # CANDIDATE
    P[:,2] *= 1.05   # CONFIRMED
    P /= (P.sum(axis=1, keepdims=True)+1e-12)

    pred = P.argmax(1)
    acc  = accuracy_score(yva, pred)
    f1m  = f1_score(yva, pred, average="macro")
    print(f"[fold {fold}] acc={acc:.4f}  f1_macro={f1m:.4f}")
    oof[va] = P

pred_all = oof.argmax(1)
acc = accuracy_score(y, pred_all)
f1m = f1_score(y, pred_all, average="macro")
print("\n===== OOF (final) =====")
print(f"Accuracy: {acc:.4f}")
print(f"F1-macro: {f1m:.4f}\n")
inv = {0:"FALSE POSITIVE",1:"CANDIDATE",2:"CONFIRMED"}
print(classification_report(y, pred_all, target_names=[inv[i] for i in [0,1,2]]))

cm = confusion_matrix(y, pred_all, labels=[0,1,2])
fig,ax = plt.subplots(); ax.imshow(cm, interpolation="nearest")
ax.set_title("Confusion Matrix (final)")
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels([inv[i] for i in [0,1,2]], rotation=45, ha="right")
ax.set_yticklabels([inv[i] for i in [0,1,2]])
for i in range(3):
    for j in range(3): ax.text(j,i,cm[i,j],ha="center",va="center")
fig.tight_layout(); plt.savefig(OUT/"confusion_matrix_final.png", dpi=160); plt.close(fig)
print(f"📊 confusion matrix → {OUT/'confusion_matrix_final.png'}")

X_t = pre_tree.fit_transform(X); X_n = pre_nn.fit_transform(X)
final_h = HGB.fit(X_t, y, sample_weight=w)
final_e = ETR.fit(X_t, y)
final_m = MLP.fit(X_n, y)
dump({"feat_cols":list(X.columns),"pre_tree":pre_tree,"pre_nn":pre_nn,
      "HGB":final_h,"ETR":final_e,"MLP":final_m,
      "weights":(0.60,0.25,0.15),"scale_cand":1.15,"scale_conf":1.05},
     OUT/"model_final.joblib")
print(f"💾 saved model → {OUT/'model_final.joblib'}")
print("✅ done.")
