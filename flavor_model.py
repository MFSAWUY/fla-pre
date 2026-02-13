# requirements: rdkit, pandas, numpy, scikit-learn
import pandas as pd
import os
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# --- helper functions ---
def mol_from_smiles(smiles) -> Chem.Mol:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    # add hydrogens & compute 3D if needed
    return m

def morgan_fp(smiles, nBits=2048, radius=2) -> np.ndarray:
    m = mol_from_smiles(smiles)
    if m is None:
        return np.zeros(nBits)
    fp = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nBits)
    arr = np.zeros((nBits,), dtype=np.int8)
    AllChem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def compute_descriptors(smiles) -> dict:
    m = mol_from_smiles(smiles)
    if m is None:
        return {}
    return {
        'MolWt': Descriptors.MolWt(m),
        'TPSA': Descriptors.TPSA(m),
        'LogP': Descriptors.MolLogP(m),
        'NumRotatableBonds': Descriptors.NumRotatableBonds(m),
        'NumHAcceptors': Descriptors.NumHAcceptors(m),
        'NumHDonors': Descriptors.NumHDonors(m),
        'AromaticProportion': Descriptors.FractionCSP3(m) # example
    }

# --- load your dataset (CSV must contain: molecule_id, smiles, flavor_intensity) ---
# prefer a correct filename and robust path handling
DEFAULT_CSV = "molecules_with_labels.csv"

def load_dataset(path=None) -> pd.DataFrame:
    csv_path = path or DEFAULT_CSV
    # if user passed a relative path, make it relative to this script
    if not os.path.isabs(csv_path):
        base = os.path.dirname(__file__)
        csv_path = os.path.join(base, csv_path)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}.\nPlease ensure the file exists or pass the correct path to load_dataset().")
    df = pd.read_csv(csv_path)

    # normalize and map common column names to expected ones
    # expected: 'smiles' and 'flavor_intensity'
    orig_cols = list(df.columns)
    col_map = {c.lower().strip(): c for c in orig_cols}

    # find SMILES column (common variants)
    smiles_candidates = ['smiles']
    smiles_col = None
    for k, v in col_map.items():
        if k in smiles_candidates or 'smiles' in k:
            smiles_col = v
            break

    # find target column for flavor intensity
    target_candidates = ['flavor_intensity', 'flavor_score', 'flavorscore', 'flavor_score']
    target_col = None
    for k, v in col_map.items():
        if k in target_candidates or any(tc in k for tc in ['flavor', 'score']):
            # prefer exact matches first
            if k in target_candidates:
                target_col = v
                break
            if target_col is None and ('flavor' in k or 'score' in k):
                target_col = v

    if smiles_col is None:
        raise KeyError(f"Couldn't find a SMILES column in CSV. Columns found: {orig_cols}")
    if target_col is None:
        raise KeyError(f"Couldn't find a flavor target column in CSV (e.g., 'Flavor_Score' or 'Flavor_Intensity'). Columns found: {orig_cols}")

    # rename to expected lowercase names for rest of script
    df = df.rename(columns={smiles_col: 'smiles', target_col: 'flavor_intensity'})

    print(f"Loaded dataset from {csv_path}. Using SMILES column '{smiles_col}' and target column '{target_col}'.")
    return df


def train_model(csv_path=None, n_estimators=500, test_size=0.2, random_state=42) -> tuple:
    """Load dataset, compute features, train a RandomForestRegressor and return the trained model and metrics.

    Returns: model, (X_train, X_test, y_train, y_test), metrics_dict
    """
    df = load_dataset(csv_path)

    # compute features
    fps = np.vstack(df['smiles'].map(lambda s: morgan_fp(s)).values)
    desc = df['smiles'].map(lambda s: pd.Series(compute_descriptors(s)))
    desc = pd.DataFrame(desc.tolist()).fillna(0).values

    X = np.hstack([fps, desc])
    y = df['flavor_intensity'].values

    # split (注意：生产中改为 scaffold split)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    model = RandomForestRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        'mae': float(mean_absolute_error(y_test, y_pred)),
        'r2': float(r2_score(y_test, y_pred)) if len(y_test) > 1 else float('nan')
    }

    print("MAE:", metrics['mae'])
    print("R2:", metrics['r2'])

    return model, (X_train, X_test, y_train, y_test), metrics


if __name__ == '__main__':
    # when executed as a script, run training on the default CSV
    train_model()
