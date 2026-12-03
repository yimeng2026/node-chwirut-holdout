# node-chwirut-holdout — 生态第一个「真数据」金标准节点

> 一个工程项目/技术主张要算「被验证」，不能靠自称，要靠**真实数据 + 拟前冻结协议 + 独立复算 + 负对照 + 明确边界**。
> 本节点用 NIST 公开基准数据集 **Chwirut2**，把一个已存在的预注册留出协议**用完全独立的 stdlib 实现重跑一遍**，并证明这套审计既能放行真信号、也能拒绝坏拟合。

## 这是什么 / 为什么是真节点

- **真数据**：NIST/ITL StRD `Chwirut2`（超声校准，响应 y vs 金属距离 x），54 观测。
  - 源：https://www.itl.nist.gov/div898/strd/nls/data/chwirut2.shtml
  - 原始 `.dat` sha256 `a325bce0…5ffb`；本仓 `data/Chwirut2.dat` 即该文件。
  - 规范化数据块（按 6 位小数排序哈希）sha256 `7c30427f…9494`。
  - 出处来自你账号已有仓 `frontier-breakthrough`（`data/` 与 `validation/chwirut-holdout-*.json`），非外部抓取。
- **拟前冻结协议**（预注册，防事后挑选）：模型 `y = exp(-b1·x)/(b2+b3·x)`（3 参数）；
  切分 `x<5.0` 训练（47 点）、`x≥5.0` 留出（7 点），留出点**不参与**拟合/选起点/调阈。
- **双通道独立复算（SID R5）**：原协议用 scipy `curve_fit`；本节点用**从零实现的 Levenberg–Marquardt（纯 stdlib，解析雅可比）**重算，作为第二个独立实现交叉核对。

## 判定结果（见 `results.json`，全部可复算）

1. **已知答案交叉核对**：在全 54 点上拟合，对比 NIST 认证参数
   `b1=0.16657666537, b2=0.0051653291286, b3=0.012150007096`
   → 我的 stdlib 求解器最大相对误差 **8.2e-11**（远优于协议 1e-4 容差）。
   这一步**证明求解器可信**，才有资格谈留出结论。
2. **留出复算（x<5 拟合 → 预测 x≥5 的 7 点）**：
   - train RMSE **3.2247**，holdout RMSE **2.0196**，ratio(hold/train) **0.63**
   - 双基线（仅用训练段）：线性 **38.97**、均值 **29.01**
   - 预注册判定门 `limited_support`（hold_rmse < 3·train_rmse 且 hold_rmse < 线性基线）→ **通过**
   → 即：3 参数模型对**连续外推到最高距离**这一具体任务给出有限支持，且独立于原实现被复现。
3. **负对照（R6 自我否证）**：把训练集砍到 3 点重拟合，同一条判定门必须**拒绝**它
   → `degrades=True`（holdout RMSE 3.69 > 2.02）、`gate_rejects_crippled_fit=True`。
   证明这套审计**不是只会盖章**，它能在坏拟合上判负。

## 诚实边界（照抄并确认原协议 boundaries，不夸大）

- 这是**单一连续切分、单个 NIST 数据集**上的外推检查，**不是**随机交叉验证，**不是**对该模型族的普适检验。
- 未产生任何独立超声测量、测量协方差估计或新物理机制。
- NIST 认证值仅用于**已知答案复现**，绝不充当留出的独立证据。
- 通过判定 = 仅此一次切分的**有限证据**，不是普适定律、不是材料发现、不证明参数内禀性。

## 证据档位（五级量表）

`machine_checked` ✓（独立 stdlib 实现复算）+ `numerically_reproduced` ✓（与原 scipy 协议 + NIST 认证双向一致）；
**未达** `externally_validated`（无第三方独立收讫，且按 SID 命题四不得自动跳级）。
**节点判定：Metric（Under Suspicion）** —— 这是可复算的数值验证节点；其科学解释（超声物理外推机理）仍属 Indicator，本节点**不作**超出数值的宣称。

## 文件

- `data/Chwirut2.dat` — NIST 原始数据（含出处头）。
- `chwirut_data.py` — stdlib 数据加载/切分/哈希。
- `verify_chwirut.py` — 从零实现的 LM 拟合 + 已知答案 + 留出 + 双基线 + 负对照。
- `test_verify.py` — 10 条硬断言（含负向：必须拒绝坏拟合）。
- `results.json` — 机器可读结果。
- `node-registry-entry.json` — 并入 `evidence-schema` registry 脊柱的条目。
- `RUN_LOG.md` / `README.md` / `LICENSE`。

## 复跑

```bash
python verify_chwirut.py        # 打印 results（stdout）+ 3 行判定（stderr）
python test_verify.py           # ALL_PASS=True，exit 0
```
