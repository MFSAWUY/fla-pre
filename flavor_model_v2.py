"""
flavor_model_v2.py
改进版分子风味预测模型：
1. 使用 scaffold split 按分子骨架划分训练/测试集；
2. 对分子描述符进行标准化；
3. 训练后自动保存模型与标准化器；
4. 提供 SMILES 列表预测接口。
"""

import os
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib


# -----------------------------
# 🧬 分子特征提取函数
# -----------------------------
def mol_from_smiles(smiles):
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def morgan_fp(smiles, nBits=2048, radius=2):
    m = mol_from_smiles(smiles)
    if m is None:
        return np.zeros(nBits)
    fp = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nBits)
    return np.array(fp)


def compute_descriptors(smiles):
    m = mol_from_smiles(smiles)
    if m is None:
        return {
            'MolWt': 0,
            'TPSA': 0,
            'LogP': 0,
            'NumRotatableBonds': 0,
            'NumHAcceptors': 0,
            'NumHDonors': 0,
            'FractionCSP3': 0
        }
    return {
        'MolWt': Descriptors.MolWt(m),
        'TPSA': Descriptors.TPSA(m),
        'LogP': Descriptors.MolLogP(m),
        'NumRotatableBonds': Descriptors.NumRotatableBonds(m),
        'NumHAcceptors': Descriptors.NumHAcceptors(m),
        'NumHDonors': Descriptors.NumHDonors(m),
        'FractionCSP3': Descriptors.FractionCSP3(m),
    }


# -----------------------------
# 📂 数据加载与处理
# -----------------------------
def load_dataset(path="molecules_with_labels.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ File not found: {path}")

    df = pd.read_csv(path)
    smiles_col = None
    target_col = None

    # 自动识别 SMILES 与风味强度列
    for col in df.columns:
        if 'smile' in col.lower():
            smiles_col = col
        if 'flavor' in col.lower() or 'intensity' in col.lower() or 'score' in col.lower():
            target_col = col

    if smiles_col is None or target_col is None:
        raise ValueError("❌ 请确保CSV中包含SMILES列和风味强度列。")

    df = df.rename(columns={smiles_col: 'smiles', target_col: 'flavor_intensity'})
    df = df.dropna(subset=['smiles', 'flavor_intensity'])
    return df


# -----------------------------
# 🔬 Scaffold Split（骨架划分）
# -----------------------------
def generate_scaffold(smiles):
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)


def scaffold_split(df, test_size=0.2, random_state=42):
    df['scaffold'] = df['smiles'].map(generate_scaffold)
    scaffolds = df['scaffold'].dropna().unique()
    np.random.seed(random_state)
    np.random.shuffle(scaffolds)

    n_test = int(len(scaffolds) * test_size)
    test_scaffolds = set(scaffolds[:n_test])
    test_df = df[df['scaffold'].isin(test_scaffolds)]
    train_df = df[~df['scaffold'].isin(test_scaffolds)]
    return train_df, test_df


# -----------------------------
# 🧠 模型训练
# -----------------------------
def train_model(csv_path="molecules_with_labels.csv"):
    print("📥 正在加载数据...")
    df = load_dataset(csv_path)

    print("🔧 正在计算特征...")
    fps = np.vstack(df['smiles'].map(morgan_fp))
    desc = pd.DataFrame(df['smiles'].map(compute_descriptors).tolist()).fillna(0).values

    # 标准化描述符
    scaler = StandardScaler()
    desc_scaled = scaler.fit_transform(desc)
    X = np.hstack([fps, desc_scaled])
    y = df['flavor_intensity'].values

    print("🧩 正在进行 Scaffold Split...")
    train_df, test_df = scaffold_split(df)
    X_train = X[train_df.index]
    X_test = X[test_df.index]
    y_train = y[train_df.index]
    y_test = y[test_df.index]

    print("🌲 正在训练随机森林模型...")
    model = RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"✅ 模型训练完成！MAE = {mae:.3f}, R² = {r2:.3f}")

    joblib.dump(model, "flavor_model.pkl")
    joblib.dump(scaler, "descriptor_scaler.pkl")
    print("💾 模型与标准化器已保存：flavor_model.pkl, descriptor_scaler.pkl")


# -----------------------------
# 🔮 预测接口
# -----------------------------
def predict_from_smiles(smiles_list, model_path="flavor_model.pkl", scaler_path="descriptor_scaler.pkl"):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    fps = np.vstack([morgan_fp(s) for s in smiles_list])
    desc = pd.DataFrame([compute_descriptors(s) for s in smiles_list]).fillna(0).values
    desc_scaled = scaler.transform(desc)
    X = np.hstack([fps, desc_scaled])

    preds = model.predict(X)
    return pd.DataFrame({"smiles": smiles_list, "predicted_flavor_intensity": preds})


# -----------------------------
# 🏁 主程序入口
# -----------------------------
if __name__ == "__main__":
    train_model()

    # 示例：预测接口
    test_smiles = ["CCO", "CC(=O)O", "CCCCCCO"]
    print("\n🔮 预测示例：")
    print(predict_from_smiles(test_smiles))
