from src.config import DATA_RAW, DATA_PROCESSED, CRS_METRIC, CRS_WGS84, GRID_CELL_SIZE_M, TRAIN_END, VAL_END, DATA_PROCESSED, OUTPUTS_MODELS
import pandas as pd
import geopandas as gpd
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, f1_score, precision_score, recall_score

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier


META_COLS = {"indx_box", "data", "idCol", "idRow", "target"}

def temporal_split(dataset):
    feature_cols = [c for c in dataset.columns if c not in META_COLS]

    dataset_train = dataset.loc[dataset.data <= TRAIN_END].copy()
    dataset_val = dataset.loc[(dataset.data > TRAIN_END) & (dataset.data <= VAL_END)].copy()
    dataset_test = dataset.loc[dataset.data > VAL_END].copy()

    return dataset_train, dataset_val, dataset_test, feature_cols

def train():
    dataset = pd.read_parquet(DATA_PROCESSED / "dataset_stac.parquet")
    dataset_train, dataset_val, dataset_test, feature_cols = temporal_split(dataset)

    res_pers = evaluate_model(dataset_test["target"], dataset_test["target_t1"].to_numpy(), threshold=0.5) # começa com threshould de chute
    res_logreg, res_logreg_test, prob_test = train_logreg(dataset_train, dataset_val, dataset_test, feature_cols)
    res_xgb, res_xgb_test, prob_xgb_test = train_xgboost(dataset_train, dataset_val, dataset_test, feature_cols)
    print("Persistência:")
    print(res_pers)
    print("Regressão Logística:")
    print(res_logreg_test)
    print("XGBoost:")
    print(res_xgb_test)

#Entennder melhor as funções a baixo
def find_best_threshold(y_true, y_prob):

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-9)
    return float(thresholds[np.argmax(f1)])

def evaluate_model(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auc_roc": roc_auc_score(y_true, y_prob),
        "auc_pr": average_precision_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
    }

#====================================
# importante
# ===================================
#No seu Treino, para cada 1 exemplo de fogo existem 117 exemplos sem fogo (701.530 / 6.014 ≈ 116,6)

#====================================
# BASELINES
# ===================================


#ENtender melhor!!!
# Regressão logistica!!
def train_logreg(train_df, val_df, test_df, feature_cols):
    pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")), # preenche os NaNs do dia 10/08 usando só a mediana do Treino
    ("scaler", StandardScaler()),                  # padroniza escalas usando só média/std do Treino
    ("clf", LogisticRegression(class_weight="balanced", max_iter=500)),
    ])
     # 1. Treinar APENAS no Treino (01–18/08)
    pipe.fit(train_df[feature_cols], train_df["target"])
      # 2. Achar o melhor threshold (corte) APENAS na Validação (19–22/08)
    prob_val = pipe.predict_proba(val_df[feature_cols])[:, 1]
    best_th = find_best_threshold(val_df["target"], prob_val)
    # 3. Avaliar no Teste intocado (23–31/08) usando o corte congelado
    prob_test = pipe.predict_proba(test_df[feature_cols])[:, 1]
    metrics_test = evaluate_model(test_df["target"], prob_test, threshold=best_th)
    metrics_test["threshold"] = best_th
    return pipe, metrics_test, prob_test

def train_xgboost(train_df, val_df, test_df, feature_cols):
    X_train, y_train = train_df[feature_cols], train_df["target"]
    X_val, y_val = val_df[feature_cols], val_df["target"]
    X_test, y_test = test_df[feature_cols], test_df["target"]

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )

    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)

    prob_val = model.predict_proba(X_val)[:, 1]
    best_th = find_best_threshold(y_val, prob_val)

    prob_test = model.predict_proba(X_test)[:, 1]
    metrics_test = evaluate_model(y_test, prob_test, threshold=best_th)
    metrics_test["threshold"] = best_th
    metrics_test["best_iteration"] = int(model.best_iteration)

    OUTPUTS_MODELS.mkdir(parents=True, exist_ok=True)
    model.save_model(OUTPUTS_MODELS / "xgb_stac.json")
    
    return model, metrics_test, prob_test

if __name__ == "__main__":
    train()