import os
import numpy as np
import pandas as pd
import pytest

import flavor_model
from flavor_model import load_dataset, morgan_fp, compute_descriptors, train_model

SAMPLE_CSV = """Molecule_ID,SMILES,Flavor_Class,Odor_Preference,Hydrophobicity,Polarizability,Molecular_Weight,Boiling_Point,Flavor_Score
Mol_001,CCO,酒香,0.8,1.2,0.45,46.07,78.37,0.75
Mol_002,CC=O,青草香,0.6,0.8,0.38,44.05,20.2,0.6
Mol_003,CCC(=O)C,果香,0.9,1.5,0.5,72.11,79.6,0.85
Mol_004,CCOC(=O)C,奶香,0.85,1.1,0.47,88.11,77.1,0.8
Mol_005,CCCCO,油脂香,0.7,1.6,0.52,88.15,138.0,0.72
"""


def test_load_dataset_tempfile(tmp_path):
    p = tmp_path / "sample.csv"
    p.write_text(SAMPLE_CSV, encoding='utf-8')
    df = load_dataset(str(p))
    assert isinstance(df, pd.DataFrame)
    assert 'smiles' in df.columns
    assert 'flavor_intensity' in df.columns
    assert len(df) == 5


def test_load_dataset_missing_raises():
    missing = os.path.join(os.getcwd(), "definitely_not_existing_12345.csv")
    with pytest.raises(FileNotFoundError):
        load_dataset(missing)


@pytest.mark.skipif(not hasattr(flavor_model, 'morgan_fp'), reason="RDKit or fingerprint function not available")
def test_morgan_fp_length():
    arr = morgan_fp("CCO")
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (2048,)
    unique_vals = set(np.unique(arr))
    assert unique_vals.issubset({0, 1})


@pytest.mark.skipif(not hasattr(flavor_model, 'compute_descriptors'), reason="RDKit or descriptors not available")
def test_compute_descriptors_keys():
    desc = compute_descriptors("CCO")
    assert isinstance(desc, dict)
    expected_keys = {
        'MolWt', 'TPSA', 'LogP', 'NumRotatableBonds',
        'NumHAcceptors', 'NumHDonors', 'AromaticProportion'
    }
    assert expected_keys.issubset(set(desc.keys()))


def test_train_model_runs(tmp_path):
    # write sample csv and run train_model to ensure it doesn't crash
    p = tmp_path / "sample.csv"
    p.write_text(SAMPLE_CSV, encoding='utf-8')
    # Should return model and splits
    model, splits, metrics = train_model(str(p), n_estimators=10, test_size=0.4, random_state=0)
    assert model is not None
    assert 'mae' in metrics and 'r2' in metrics
    X_train, X_test, y_train, y_test = splits
    # basic shape checks
    assert X_train.shape[0] == len(y_train)
    assert X_test.shape[0] == len(y_test)

