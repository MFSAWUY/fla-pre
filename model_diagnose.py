import numpy as np
import pandas as pd
import joblib
import flavor_model

# 如果你是从 train_model 返回 splits 和 model，那么直接用它们：
# model, (X_train, X_test, y_train, y_test), metrics = flavor_model.train_model(csv_path, n_estimators=10, test_size=0.2)
# 下面假设你已经有 model, X_test, y_test 变量；如果没有，调用 train_model 获取。

# 示例：重新训练一次（快速，n_estimators 可设小值）
model, (X_train, X_test, y_train, y_test), metrics = flavor_model.train_model(csv_path=None, n_estimators=50, test_size=0.2, random_state=42)

y_true = np.array(y_test)
y_pred = model.predict(X_test)

# 基本统计
print("y_test: mean=%.6f, std=%.6f, min=%.6f, max=%.6f, n=%d" % (y_true.mean(), y_true.std(), y_true.min(), y_true.max(), len(y_true)))

# SS calculations
ss_tot = np.sum((y_true - y_true.mean())**2)
ss_res = np.sum((y_true - y_pred)**2)
r2_manual = 1 - ss_res / ss_tot if ss_tot != 0 else float('nan')
print("SS_tot=%.6e, SS_res=%.6e, R2_manual=%s" % (ss_tot, ss_res, r2_manual))

# baseline MAE by predicting mean
baseline_pred = np.full_like(y_true, y_true.mean(), dtype=float)
baseline_mae = np.mean(np.abs(y_true - baseline_pred))
from sklearn.metrics import mean_absolute_error
print("model MAE=%.6f, baseline(mean) MAE=%.6f" % (mean_absolute_error(y_true, y_pred), baseline_mae))

# 查找误差最大的样本
errors = np.abs(y_true - y_pred)
idx = np.argsort(-errors)  # 降序
topk = min(10, len(idx))
print("Top %d largest abs errors (index, true, pred, abs_err):" % topk)
for i in idx[:topk]:
    print(i, y_true[i], y_pred[i], errors[i])

# 若你想检查哪些 SMILES 导致特征为零（可能是解析失败）
import pandas as pd, os
# 读取同一 CSV（为安全起见，传入训练时使用的 csv_path）
df = flavor_model.load_dataset(None)  # 或传入实际 csv 路径
# 找到那些 morgan fingerprint 全零的行
fp_sums = df['smiles'].map(lambda s: flavor_model.morgan_fp(s).sum())
bad_fp_idx = [i for i,v in enumerate(fp_sums) if v == 0]
print("indices with zero fingerprint:", bad_fp_idx)