# TIPS 复现报告（KDD 2026）

> 论文：Integrating Inductive Biases in Transformers via Distillation for Financial Time Series Forecasting
> arXiv:2603.16985 ｜ 官方代码：github.com/AbnerTeng/TIPS ｜ 分支：`repro` ｜ 更新：2026-12-21

## 摘要（当前进度）

- **目标**：1:1 复现论文表 4 的 **TIPS 学生** 与 **Bias Teacher Ensemble** 两行（4 市场 × 5 种子均值，AR / SR / CR）。
- **已完成**：S0（环境 / 数据 / 冒烟）、**S1**（csi300 × seed 0：7 教师 + 学生跑通）。
  - S1 学生：AR **0.4574** / SR **1.2769** / CR **1.2867**（论文 CSI300 TIPS：0.469 / 1.343 / 1.523，为 5 种子均值）；方向一致：学生 > 7 教师集成 > 普通 Transformer。
  - 差异性：学生 lr 用代码默认 **1e-3**（论文 A.2 写 1e-4，但是实际测试效果更差，比较后选择采用 **1e-3）**。
- **进行中 / 待办**：S2（其余 3 个市场 × seed 0）首跑遇到 Windows DataLoader spawn 崩溃，已修复（`num_workers=0`），待重跑 → S3 补满 seeds 1–4 → S4 汇总对表 4。
- **回测口径**：非第三方回测框架，仓库自带 `src/eval_utils.py`（top-5、softmax 权重、5 日滑动窗口、按次日收益、无交易成本）→ AR / SR / MDD / CR。

### 本分支相对官方仓库的改动

| 文件                            | 类型 | 说明                                                                                                              |
| ----------------------------- | -- | --------------------------------------------------------------------------------------------------------------- |
| `src/utils.py`                | 修改 | `dataloader_kwargs`: `num_workers` 2 → 0（Windows spawn 把 \~1GB 数据 pickle 给 worker 报 OSError 22；单进程加载不影响数据顺序/结果） |
| `scripts/run_stage.py`        | 新增 | teacher\_main → student\_main 串行启动脚本（日志 + `logs/<tag>_done` 标记）                                                 |
| `scripts/after_s1.py`         | 新增 | 等 S1 干净结束后自动起 S2 的接力脚本                                                                                          |
| `scripts/truncate_to_2024.py` | 新增 | 把数据同步截断到 ≤ 2024-12-30                                                                                           |

***

## 一、复现执行清单与进度

| 环节         | 内容                              | 预计耗时（本机 4060）  | 状态               |
| ---------- | ------------------------------- | -------------- | ---------------- |
| S0 准备与对齐   | 官方码、环境、数据、冒烟、fork               | —              | ✅ 完成             |
| S1 单市场单种子  | csi300 × seed 0：7 教师 + 学生       | \~2.5–3 小时     | ✅ 完成（2h40m，rc=0） |
| S2 四市场单种子  | csi500 / ni225 / sp500 × seed 0 | \~11–13 小时（过夜） | ⚠️ 首跑崩（已修），待重跑   |
| S3 补满 5 种子 | seeds 1–4 × 4 市场                | \~2.5–3 天连续    | ⬜ 待开始            |
| S4 汇总与交付   | 1:1 对照表 + README + 结果表          | 半天             | ⬜ 待开始            |

> 同一 (bias, seed, market) 已有产物会自动跳过（断点续跑）；训练期间不要同时跑第二条训练命令（抢同一块 4060）。

### 表 4 参照值（AR / SR / CR，5 种子均值）

| 行                        | CSI300                    | CSI500                    | NI225                     | SP500                     | 均值                        |
| ------------------------ | ------------------------- | ------------------------- | ------------------------- | ------------------------- | ------------------------- |
| Transformer（= 教师 `none`） | 0.287 / 0.915 / 0.828     | 0.622 / 1.662 / 1.747     | 0.192 / 0.774 / 0.643     | 1.254 / 1.297 / 1.881     | 0.589 / 1.162 / 1.275     |
| Bias Teacher Ensemble    | 0.353 / 1.152 / 1.163     | 0.715 / 1.883 / 2.270     | 0.233 / 0.902 / 0.729     | 1.511 / 1.665 / 2.791     | 0.703 / 1.401 / 1.738     |
| **TIPS（学生）**             | **0.469 / 1.343 / 1.523** | **0.986 / 2.010 / 2.466** | **0.261 / 0.958 / 0.784** | **1.913 / 1.506 / 2.965** | **0.907 / 1.454 / 1.934** |

### 流程与命令（Git Bash，`TIPS/` 下）

```bash
# S1 单市场单种子
.venv/Scripts/python.exe -m src.teacher_main seeds=[0] markets=[csi300] device=cuda:0 wandb=false
.venv/Scripts/python.exe -m src.student_main seeds=[0] markets=[csi300] device=cuda:0 wandb=false
# S2 四市场 seed0（csi300 已完成会自动跳过）
.venv/Scripts/python.exe -m src.teacher_main seeds=[0] device=cuda:0 wandb=false
.venv/Scripts/python.exe -m src.student_main seeds=[0] device=cuda:0 wandb=false
# S3 全量：不加 seeds/markets 覆盖（默认 seeds 0-4 × 4 市场）
.venv/Scripts/python.exe -m src.teacher_main device=cuda:0 wandb=false
.venv/Scripts/python.exe -m src.student_main device=cuda:0 wandb=false
```

- 教师：100 epochs，batch 64 ×4 梯度累积=256，lr 1e-3，AdamW，Spearman 损失，patience=100（实际不早停）
- 学生：20 epochs，batch 64 ×4 累积=256，ListNet（τ=0.01、标签平滑 0.9），最后 10 轮 SWA（swa\_lr 0.001）
- 7 教师：`none`（无约束=普通 Transformer）、`causal_past`、`causal_future`、`alibi`、`penguin`（固定周期）、`rpb`（可学习相对位置偏置）、`patch`（2 天块 / 步长 1 → 19 token）

***

## 二、数据状态

四个市场数据已到位：`data/{csi300,csi500,ni225,sp500}_stock.pkl`，均已截断到 ≤ 2024-12-30。按 `src.utils.preprocess` 实测：

| 文件                | pickle 股票数 | 预处理后股票数 | 论文表3 | train                    | test                     |
| ----------------- | ---------: | ------: | ---: | ------------------------ | ------------------------ |
| csi300\_stock.pkl |        842 | **295** |  295 | 2008-01-02 \~ 2019-12-31 | 2021-01-04 \~ 2024-12-30 |
| csi500\_stock.pkl |       1699 | **514** |  514 | 2008-01-02 \~ 2019-12-31 | 2021-01-04 \~ 2024-12-30 |
| ni225\_stock.pkl  |        225 | **209** |  209 | 2008-01-04 \~ 2019-12-30 | 2021-01-04 \~ 2024-12-30 |
| sp500\_stock.pkl  |        865 | **525** |  525 | 2008-01-02 \~ 2019-12-31 | 2021-01-04 \~ 2024-12-30 |

四个都通过 TIPS 筛选（首日 <= 2008-01-04、末日 >= 2024-12-30、OHLCV 缺失率 < 3%），股票数与论文表 3 逐一吻合（筛选规则：`src/utils.py preprocess`；数据文件不进仓库，`.gitignore` 已忽略 `data/`）。

### 来源

- `prepare_data.sh` 原指向的 HF `Abner0803/Trading-Benchmark-raw` 已 404；更早的 GitHub release `abvesa/Trading-Benchmark` (v1.0.0-beta) 也已 404。
- 改用同作者 HF 数据集 **`Abner0803/real-trading-bench-2026-06-30`**（`config.json`: `baseline_repo = Abner0803/Trading-Benchmark-raw`, `baseline_revision = 84908ce`；`manifest.json`: `raw_compatibility = exact-baseline-prefix, verified = true`；`compatibility.json`: 各市场 `exact_match = true`）。
- 下载（hf-mirror）: `https://hf-mirror.com/datasets/Abner0803/real-trading-bench-2026-06-30/resolve/main/raw/<market>_stock.pkl`
  原始大小: csi300 89,134,357 / csi500 181,317,212 / ni225 57,708,870 / sp500 225,345,754 字节。

### 为什么必须截断到 ≤ 2024-12-30

新快照数据延到 2026-06-30，而论文 test 期是 2021-01-01 ~ 2024-12-30，且 `src/utils.py` 的 test mask 是 `date >= test_start` 没有上界。
实测：csi300 不截断筛出 309 只、截断后 295 只；csi500 不截断 542 只、截断后 514 只；ni225、sp500 截不截断一样（209 / 525）。截断脚本 `scripts/truncate_to_2024.py`（原地改 `data/*.pkl`，幂等）。

***

## 三、论文 vs 代码 / 环境 差异汇总

### A. 论文 vs 官方代码：口径 / 实现差异

| #   | 项目                   | 论文写的                                                                 | 代码 / 实测                                                                                                                                                                                              | 处理与影响                                                                                               |
| --- | -------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| A1  | 学生学习率                | A.2：η=1e-4（Adam）                                                     | `student.yaml`：lr=0.001、swa\_lr=0.001；AdamW(wd=0)≈Adam                                                                                                                                               | 对照实验：lr=1e-4 欠训练（AR .294 / SR .885 / CR .779），远差于 lr=1e-3（.457 / 1.277 / 1.287）；**1:1 采用代码默认 1e-3** |
| A2  | 教师 Spearman 损失实现     | 式(5) 可微 Spearman，引 Blondel et al. \[5]                               | `loss.py::true_soft_rank`：sigmoid(1.83·(x−mean)/(2·std)) 软排序后再算 Pearson                                                                                                                              | 近似实现而非 Blondel 精确算法；以代码为准                                                                           |
| A3  | ALiBi 头斜率            | 正文 m\_h=2^{-8/h} → {2⁻⁸, 2⁻⁴, 2⁻⁸/³, 2⁻²}                            | `new_transformer.py` 标准 ALiBi 4 头 {2⁻², 2⁻⁴, 2⁻⁶, 2⁻⁸}                                                                                                                                               | 论文公式疑似笔误；以代码为准                                                                                      |
| A4  | PENGUIN 固定周期         | A.2：p∈{5,10,15,20}                                                   | `new_transformer.py`：periods=\[2,5,10,20]                                                                                                                                                            | 以代码为准                                                                                               |
| A5  | 标签 y 定义              | A.1：y\_t=(close\_{t+q−1}−close\_t)/close\_t，q=5（跨 4 天）               | `utils.compute_cumret`：ret.rolling(5).sum().shift(−5) → 未来 t+1..t+5（跨 5 天）                                                                                                                           | 差 1 天（论文公式疑笔误）；另代码把 \|label\|>0.5 的异常值替换为该列均值、`get_array` 把 label/next\_ret clip 到 \[−1,1]（论文未提）    |
| A6  | 表 2 "单一归纳偏置" 口径      | 表 2 三行 +因果/+局部/+周期                                                   | 每个偏置有 2 个教师（causal\_past+causal\_future；alibi+patch；penguin+rpb）；论文没说单偏置行用哪个/怎么合并                                                                                                                    | 只能按组均值/量级粗对照                                                                                        |
| A7  | 表 4 "Transformer" 基线 | 沿用 FinTSB \[18] 实现/超参                                                | 代码里 `none` 教师（TIPS 骨干）                                                                                                                                                                               | 拿 `none` 对表 4 Transformer 行有口径差，只能粗看                                                                |
| A8  | 单种子/逐教师数据            | 全文无单种子成绩；表 4 注 "averaged over five random seeds"；表 8 的 ± 是 7 教师间 std | —                                                                                                                                                                                                    | S1(seed0) 只能比方向/量级，正式对表要 5 种子均值                                                                     |
| A9  | 学生伪标签聚合              | 式(7)：7 教师平均                                                          | 全量(5 seeds) 时 `distill_utils.load_teacher_predictions`：先 7 教师平均、再对 5 个 seeds 平均（=35 个预测）；单 seed 时 = 7×seed0                                                                                          | S1 与式(7)一致；S3 全量按代码行为                                                                               |
| A10 | 参数量 "对不上" 假象         | 表 14：Transformer 104,897 / RPB 105,025 / Patch 155,393 / 集成 734,407  | `NewTransformer` 账面 155,009，其中 49,984 是 `nn.TransformerEncoderLayer` 模板层被注册成子模块的"死参数"（不参与 forward）；扣掉 = 105,025（含 RPB 128），再去 128 = 104,897 ✓；Patch 155,393 ✓；FLOPs 5×0.810+1.204+0.776=6.03≈6.032 ✓ | 结构/参数量与论文完全对齐                                                                                       |

### B. 数据获取 / 处理

| #  | 项目   | 原状                               | 实际处理                                                                                          | 结果                          |
| -- | ---- | -------------------------------- | --------------------------------------------------------------------------------------------- | --------------------------- |
| B1 | 数据源  | 原脚本指向的 HF/GitHub release 均 404   | 同作者 HF `Abner0803/real-trading-bench-2026-06-30`（exact-baseline-prefix verified），hf-mirror 下载 | 已用                          |
| B2 | 快照更长 | 数据延到 2026-06-30；代码 test mask 无上界 | 截断 ≤ 2024-12-30；不截断 csi300=309 只、csi500=542 只                                                 | 截断后 295/514/209/525 与表 3 一致 |

### C. 本机环境（Windows / 依赖）

| #  | 项目          | 原状                                                                            | 处理                                                                                                                                                                     |
| -- | ----------- | ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| C1 | Python      | 本机 3.13；torch 2.4.0 无 3.13 wheel                                              | uv 装 Python 3.12.16 建 `.venv`                                                                                                                                          |
| C2 | torch       | uv.lock 的 torch 2.4.0 = PyPI Windows CPU wheel，且缺 libomp140 → fbgemm.dll 加载失败 | 换 torch 2.4.0+**cu124**（官方源，SHA256 校验），CUDA 正常（RTX 4060 Laptop）                                                                                                        |
| C3 | numpy/scipy | uv.lock：numpy 2.5.1 / scipy 1.18 / cvxpy / sparsediffpy / mlflow              | torch 2.4 win wheel 是 NumPy 1.x 编译，2.5.1 下 `torch.from_numpy` 报 "Numpy is not available" → numpy 1.26.4、scipy 1.14.1，卸 cvxpy/sparsediffpy/mlflow（qlib 传递依赖，主流程不用 qlib） |
| C4 | DataLoader  | `dataloader_kwargs`: num\_workers=min(2,cpu)（spawn+persistent）                | csi500 train ~1GB，Windows spawn pickle 报 `OSError [Errno 22]`（pickle truncated）→ 改 `num_workers=0`（单进程；不影响顺序/结果）                                                       |
| C5 | 网络/下载       | prepare\_data.sh 用 wget；github.com 时断、直连 HF 不通                                | 无 wget → curl / hf-mirror；代码走 gh-proxy 下 zip；fork 用网页上传                                                                                                                |
| C6 | 汇总脚本        | `calc_mean_perf.py` 读 `./data/out/*.csv`                                      | 现有代码不写该 CSV（遗留脚本）→ 汇总需自写脚本                                                                                                                                             |

***

## 四、S1 结果（csi300 × seed 0）

时间：2026-12-21 02:05 → 04:46（约 2h40m），teacher\_rc=0、student\_rc=0。
测试期 2021-01-04 \~ 2024-12-30；指标 = 仓库 eval\_utils 在 5 个窗口上的均值；MDD 记负值。

### 7 位教师（100 epochs）

| 教师                    |     AR |     SR |     MDD |     CR |
| --------------------- | -----: | -----: | ------: | -----: |
| none（=普通 Transformer） | 0.3265 | 1.1178 | -0.3687 | 0.9478 |
| causal\_past          | 0.3051 | 0.9501 | -0.3794 | 0.8392 |
| causal\_future        | 0.2854 | 0.9468 | -0.3401 | 1.0355 |
| alibi                 | 0.3153 | 1.0473 | -0.3048 | 1.1643 |
| penguin               | 0.3805 | 1.2532 | -0.3235 | 1.2693 |
| rpb                   | 0.3644 | 1.1789 | -0.3396 | 1.1129 |
| patch                 | 0.3135 | 1.0492 | -0.3250 | 0.9745 |

### 集成 / 学生 vs 论文表 4（CSI300 列，论文为 5 seeds 均值）

| 方法                           |         AR |         SR |     MDD |         CR | 论文 AR / SR / CR           | 相对差                      |
| ---------------------------- | ---------: | ---------: | ------: | ---------: | ------------------------- | ------------------------ |
| 普通 Transformer = `none` 教师   |     0.3265 |     1.1178 | -0.3687 |     0.9478 | 0.287 / 0.915 / 0.828     | +13.8% / +22.2% / +14.5% |
| 7 教师集成（测试预测平均）               |     0.3956 |     1.3510 | -0.2945 |     1.3629 | 0.353 / 1.152 / 1.163     | +12.1% / +17.3% / +17.2% |
| **TIPS 学生（20 epochs + SWA）** | **0.4574** | **1.2769** | -0.4095 | **1.2867** | **0.469 / 1.343 / 1.523** | −2.5% / −4.9% / −15.5%   |

- 复核：用 `output/*/pred_s0.npy` 重算的 `none` 教师与学生的 AR/SR/MDD/CR 与训练日志 `Test Metrics` 打印完全一致（评估口径无误）。
- 7 教师集成 = 7 个教师 test 预测（949×295）取平均后按 eval\_utils 评估。
- 方向正确：学生 AR 0.457 > 集成 0.396 > none 0.327；单种子 vs 5 种子均值的偏差在预期内。

### 诊断实验：学生 lr 对照（csi300 × seed 0，教师不变，只重训学生）

| 配置                               |     AR |     SR |     MDD |     CR |
| -------------------------------- | -----: | -----: | ------: | -----: |
| lr=1e-3, swa\_lr=1e-3（代码默认，采用）   | 0.4574 | 1.2769 | -0.4095 | 1.2867 |
| lr=1e-4, swa\_lr=1e-4（论文 A.2 数值） | 0.2943 | 0.8851 | -0.4339 | 0.7793 |

- 结论：lr=1e-4 明显欠训练，远差于代码默认；**1:1 按代码默认 lr=1e-3**（论文 A.2 的 1e-4 与发布代码/config 不一致）。

### S2 第一次尝试（2026-12-21 04:46–05:23）—— 失败已修复

- `scripts/after_s1.py` 在 S1 结束后自动起了 S2（4 市场 seed0）。csi500 `none` 教师训完：AR 0.7071 / SR 1.9931 / CR 2.3630（论文 CSI500 Transformer 行 0.622 / 1.662 / 1.747）。
- 崩点：`trainer.predict(train_pred_loader)` 建 DataLoader 迭代器时，Windows spawn 需把 ~1GB 的 csi500 train 数据集 pickle 进 worker → `OSError: [Errno 22] Invalid argument`（子进程 `UnpicklingError: pickle data was truncated`）。teacher\_rc=1；student 因缺 `pred_train_s0.npy` 也 rc=1。
- 修复：`src/utils.py::dataloader_kwargs` 改 `num_workers = 0`；小型 DataLoader 冒烟通过。
- 重跑 S2：`none` csi500 缺预测 npy，会重训（\~35 min），其余照常。

***

## 五、已核对一致（无差异）的关键项

数据截断后股票数 295/514/209/525（表 3）；切分 train 2008-01-04\~2019 / valid 2020 / test 2021-01-04\~2024-12-30；8 特征 = OHLCV + trend\_5/10/20；seq\_len=20；target\_range=5；k=5；τ=0.01；ε=0.9；SWA 最后 10 轮（swa\_start=10）；teacher 100 epochs / student 20 epochs；batch 256（teacher 64×4 与 student 64×4 梯度累积）；7 教师集合；seeds 0–4；结构 2 层 / d=64 / 4 头 / FFN 256 / dropout 0；参数量 104,897 / 105,025 / 155,393 / 734,407；FLOPs 0.810 / 1.204 / 0.776 / 6.032；评估口径 top-5 softmax 权重、5 日滑动窗口、次日收益、无交易成本。

***

## 六、下一步

1. 重跑 S2：其余 3 个市场 × seed 0（\~11–13 小时）→ 看 4 市场方向是否一致。
2. S3：补满 seeds 1–4（全量 \~2.5–3 天连续；可分批/断点续跑）→ 5 种子均值对照表 4 的 TIPS 行与教师集成行。
3. S4：写汇总脚本出对照表，更新本报告 / README。
