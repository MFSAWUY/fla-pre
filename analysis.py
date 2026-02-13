# We'll run a self-contained example that either uses RDKit (if installed in this environment)
# or falls back to a deterministic mock implementation so you can see the exact
# intermediate objects (df, fingerprints, descriptors, X, y) and how shapes change step-by-step.

import numpy as np
import pandas as pd

# Try to import RDKit; if it's not available, we'll use mock implementations.
use_rdkit = True
try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Descriptors
except Exception as e:
    use_rdkit = False
    rdkit_error = str(e)

def mol_from_smiles(smiles):
    """
    Try to parse SMILES to RDKit Mol if RDKit is available.
    If RDKit not available, return a simple marker (the SMILES itself).
    """
    if use_rdkit:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        return m
    else:
        # In the mock case, treat empty/None as invalid; otherwise return the string
        if smiles is None or not isinstance(smiles, str) or smiles.strip() == "":
            return None
        return smiles  # marker object for mock path

def morgan_fp(smiles, nBits=2048, radius=2):
    """
    Return a numpy array (0/1) of length nBits.
    If RDKit is available, compute a real Morgan fingerprint.
    Otherwise produce a deterministic pseudo-fingerprint from the SMILES string.
    """
    m = mol_from_smiles(smiles)
    if m is None:
        return np.zeros(nBits, dtype=np.int8)
    if use_rdkit:
        fp = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nBits)
        arr = np.zeros((nBits,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    else:
        # deterministic pseudo fingerprint: hash characters into bits
        arr = np.zeros(nBits, dtype=np.int8)
        h = abs(hash(smiles))
        # set a few positions based on hash and characters
        for i, ch in enumerate(smiles[:min(10, len(smiles))]):
            idx = (ord(ch) * (i+1) + h) % nBits
            arr[idx] = 1
        # also use some bits from the overall hash
        for i in range(5):
            idx = (h >> (i*5)) % nBits
            arr[idx] = 1
        return arr

def compute_descriptors(smiles):
    """
    Return a dict of descriptors. If RDKit exists compute real descriptors.
    Otherwise produce simple numeric heuristics so outputs are visible and sensible.
    """
    m = mol_from_smiles(smiles)
    if m is None:
        return {}
    if use_rdkit:
        return {
            'MolWt': Descriptors.MolWt(m),
            'TPSA': Descriptors.TPSA(m),
            'LogP': Descriptors.MolLogP(m),
            'NumRotatableBonds': Descriptors.NumRotatableBonds(m),
            'NumHAcceptors': Descriptors.NumHAcceptors(m),
            'NumHDonors': Descriptors.NumHDonors(m),
            'AromaticProportion': Descriptors.FractionCSP3(m)  # note: example placeholder
        }
    else:
        # mock numeric descriptors based on simple string heuristics
        s = smiles
        return {
            'MolWt': float(sum(ord(c) for c in s) % 200) + len(s),
            'TPSA': float((s.count('O')*20 + s.count('N')*10)),
            'LogP': float((s.count('C') - s.count('O')) / max(1, len(s))),
            'NumRotatableBonds': float(max(0, s.count('-') + s.count('/') - 0)),
            'NumHAcceptors': float(s.count('O') + s.count('N')),
            'NumHDonors': float(s.count('N')*0.5),
            'AromaticProportion': float(s.count('c') / max(1, len(s)))
        }

# --- Create a small example dataset ---
data = {
    'smiles': [
        'CCO',        # ethanol
        'CC(=O)O',    # acetic acid
        'c1ccccc1',   # benzene (lowercase aromatic in SMILES)
        'C1CCCCC1',   # cyclohexane
        'CCN(CC)CC',  # triethylamine-like
        'invalid_smiles',  # intentionally invalid-ish (mock will treat as string; RDKit may parse None)
    ],
    # example target values (flavor_intensity), could be regression targets
    'flavor_intensity': [0.1, 0.4, 0.9, 0.2, 0.6, 0.0]
}
df = pd.DataFrame(data)

print("Using RDKit?" , use_rdkit)
if not use_rdkit:
    print("RDKit import error (environment likely missing RDKit):", rdkit_error)

print("\n--- Original DataFrame (df) ---")
print(df)

# --- Step 1: compute fingerprints ---
fps_series = df['smiles'].map(lambda s: morgan_fp(s, nBits=64, radius=2))  # use 64 bits for compact display
print("\nType of fps_series elements:", type(fps_series.iloc[0]))
print("First fingerprint (as array):\n", fps_series.iloc[0])

# Stack into a 2D numpy array
fps = np.vstack(fps_series.values)
print("\nFingerprints matrix shape (fps.shape):", fps.shape)
print("Fingerprint dtype:", fps.dtype)
print("First two fingerprint rows:\n", fps[:2])

# --- Step 2: compute descriptors ---
desc_series = df['smiles'].map(lambda s: pd.Series(compute_descriptors(s)))
desc_df = pd.DataFrame(desc_series.tolist())  # keep as DataFrame to show column names
print("\n--- Descriptor DataFrame (before fillna) ---")
print(desc_df)

desc_df_filled = desc_df.fillna(0)
print("\n--- Descriptor DataFrame (after fillna(0)) ---")
print(desc_df_filled)

desc = desc_df_filled.values
print("\nDescriptor matrix shape (desc.shape):", desc.shape)
print("Descriptor dtype:", desc.dtype)
print("Descriptor matrix (first rows):\n", desc[:3])

# --- Step 3: combine features ---
X = np.hstack([fps, desc])
print("\nCombined feature matrix X shape (X.shape):", X.shape)
print("First row of X (concatenated fingerprint + descriptors):\n", X[0])

# --- Step 4: target vector y ---
y = df['flavor_intensity'].values
print("\nTarget vector y shape (y.shape):", y.shape)
print("y:", y)

# For clarity, show DataFrame where we keep everything together (useful for inspection)
combined_df = df.copy()
# Add fingerprint as bytes-string for display (not recommended in production)
combined_df['fp_sample'] = fps.tolist()
combined_df = pd.concat([combined_df, desc_df_filled], axis=1)
print("\n--- Combined DataFrame with descriptors added (for inspection) ---")
print(combined_df.head())

# Return the main objects so the notebook shows them as outputs
X, y, fps, desc_df_filled, df


