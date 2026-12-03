# RUN_LOG — node-chwirut-holdout

## 环境
- OS: win32 / Python 3 (scoop), stdlib only（无 numpy / scipy）。
- 数据：`data/Chwirut2.dat`（NIST/ITL StRD Chwirut2）。

## 步骤与实测

1. 读数据：`n_obs=54`，`train=47 (x<5.0)`，`holdout=7 (x>=5.0)`，
   与 `frontier-breakthrough/validation/chwirut-holdout-protocol.json` 一致。
2. 已知答案交叉核对：全 54 点，两个起点各跑 LM，取 RSS 最低者：
   fitted `b1=0.1665766653563, b2=0.0051653291284, b3=0.0121500070963`
   vs NIST 认证，`max_rel_error = 8.20827e-11` → within_1e-4 = **True**。
3. 预注册留出：x<5 拟合 → 预测 x≥5：
   `train_rmse=3.2247, holdout_rmse=2.0196, ratio=0.6263`
   `baseline_linear_holdout_rmse=38.9748, baseline_mean_holdout_rmse=29.0091`
   判定门 `limited_support = True`。
4. 负对照：x<5 的前 3 点拟合 → 预测留出 7 点：
   `holdout_rmse_on_3pt=3.691 > 2.02` → degrades=True，且同门判定
   `gate_rejects_crippled_fit=True`（坏拟合被拒）。
5. `test_verify.py` 十条断言全过，`ALL_PASS=True`，`exit=0`。

## 哈希
- `data/Chwirut2.dat`（原始文件）sha256 = `a325bce0241a4e0d059644b06558095fa06f0765943c559ae0f0b3aeeffe5ffb`
- 规范化数据块 sha256 = `7c30427fd05f7a5155bf49b34b413cced8261e4220d67a866a6bd56bd869e494`
- 协议文件（来自 frontier-breakthrough）`chwirut-holdout-protocol.json` sha256 = `fe0772a5…05193`（见其 verification.json）

## 结论
独立 stdlib 实现复现了既有 scipy 预注册协议的**已知答案**与**留出判定**，并通过负对照证明审计的否证能力。节点档位 `machine_checked + numerically_reproduced`；判定 **Metric（Under Suspicion）**，不越界宣称物理机理。
