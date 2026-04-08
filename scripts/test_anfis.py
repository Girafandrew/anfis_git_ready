"""
🧪 TESTE DO ANFIS OTIMIZADO 97%
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
from anfis_optimized import ANFISProOptimized

print("🧪 TESTE DO ANFIS OTIMIZADO 97%")
print("="*60)

dataset_candidates = [
    PROJECT_ROOT / 'data' / 'dataset_corrigido_20260225_004659.csv',
    PROJECT_ROOT / 'datasets' / 'dataset_corrigido_20260225_004659.csv',
    PROJECT_ROOT / 'dataset_corrigido_20260225_004659.csv',
]

dataset_path = None
for candidate in dataset_candidates:
    if candidate.exists():
        dataset_path = str(candidate)
        break

if dataset_path is None:
    print("❌ Dataset não encontrado")
    exit()

print(f"✅ Dataset encontrado\n📂 Carregando dados...")
df = pd.read_csv(dataset_path, nrows=100000)

# Converter label
df['label'] = df['label'].astype(int)

# Balancear amostras
sample_size = 5000
df_class0 = df[df['label']==0].sample(min(sample_size, len(df[df['label']==0])), random_state=42)
df_class1 = df[df['label']==1].sample(min(sample_size, len(df[df['label']==1])), random_state=42)
df_sample = pd.concat([df_class0, df_class1])

print(f"   📊 Amostra: {len(df_sample)} (C0:{len(df_class0)} C1:{len(df_class1)})")

# Preparar
if 'data_source' in df_sample.columns:
    df_sample = df_sample.drop('data_source', axis=1)

X = df_sample.drop('label', axis=1).values
y = df_sample['label'].values

# Normalizar
X = StandardScaler().fit_transform(X)

# Selecionar 8 features
selector = SelectKBest(score_func=mutual_info_classif, k=8)
X_sel = selector.fit_transform(X, y)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_sel, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

print(f"   📊 Train:{X_train.shape[0]} Val:{X_val.shape[0]} Test:{X_test.shape[0]}\n")

# Treinar
print(f"🧠 Treinando ANFIS (50 épocas)...\n")
model = ANFISProOptimized(n_rules=8, n_epochs=50, initial_lr=0.01, n_features=8)
model.fit(X_train, y_train, X_val, y_val, verbose=True)

# Avaliar
print(f"\n📊 RESULTADOS:")
print("="*60)

y_pred_test, _ = model.predict(X_test)

acc = accuracy_score(y_test, y_pred_test)
prec = precision_score(y_test, y_pred_test, zero_division=0)
rec = recall_score(y_test, y_pred_test, zero_division=0)
f1 = f1_score(y_test, y_pred_test, zero_division=0)

print(f"Accuracy:  {acc:.4f} ({acc*100:.1f}%)")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"\n✅ TESTE CONCLUÍDO!")
