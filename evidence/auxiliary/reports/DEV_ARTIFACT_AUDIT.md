# DEV_ARTIFACT_AUDIT — DEV 离折工件可用性核查

日期 2026-11-19｜只读核查，未生成任何新预测、未训练、未访问官方测试情节｜起点 `a3a43bd`

**结论：A/P 的 DEV 离折概率工件 `ARTIFACT_MISSING`；S 臂的离折概率完整可用。
因此阶段 3/4 的 A/P 真实数据敏感性分析不成立（`NOT_RUN`）。**

---

## 1 搜索范围

在 `D:/workbuddy-work/19` 下枚举 `dev_*/**`、`_crps_*.npz` 与全部 `.npz/.npy/.json/.jsonl/.pkl`
（共 41 个 npz），按三条件筛选：二维、9 列、行数 > 5000 的浮点矩阵（即「逐帧 9 类概率」）。
另外逐个读取 `dev_context_increment_v1/results/*.jsonl` 的记录字段，确认其中不含逐帧数组。

## 2 可用工件

| 工件 | 形状 / 内容 | SHA-256 前 16 | 角色 |
|---|---|---|---|
| `_crps_full_grid.npz` | 185,451 帧；`grid_ep/grid_t/grid_label/grid_date/is_bg/ALL` | `558ce18a16b9c79c` | DEV 网格与标签（与协议记录 `558ce18a16b9` 一致） |
| `_crps_objects.npz` | 逐帧物体归属 | `89ced69709069b73` | 物体折定义（与协议 `89ced6970906` 一致） |
| `dev_revalidation_v1/cache/folds.pkl` | 17 折 `tr/trA/test_frames/A_o/cw_o` | — | 折划分、冻结转移矩阵与类权 |
| `dev_revalidation_v1/cache/sf_fold{00..16}.npz` | `test_frames`＋`sf`(N,9)＋`sf60`(N,9) | 如 `87ab400cac72b28c`…`b1e2ad7039c7cb61` | **S 臂逐帧离折概率**（唯一完整的臂） |
| `dev_revalidation_v1/DEV_REVALIDATION_RESULTS.json` | 17 折×3 种子的 SF/R0re/R1/R2 汇总与逐折值 | `72de1f7cdd31cd93` | 冻结 DEV 评分记录 |
| `dev_revalidation_v1/results/fold_results.jsonl` | 51 条任务级 `arms.SF.seg_f1` 等 | `d78dd091d1b591c5` | 逐任务评分 |
| `dev_context_increment_v1/results/s4_results.jsonl` | 51 条（17 折×3 种子），5 臂 `seg_f1`＋逐情节 `ep_f1` | — | **A_skill 的 DEV 评分记录** |
| `dev_context_increment_v1/results/s4_supp.jsonl` | 51 条，`probe_noctx/A_check/Dual2` 的 `seg_f1`＋`ep_f1` | — | **probe_noctx（P 的 DEV 对应臂）评分记录** |
| `dev_h9_v1/results/pred_seed{0,1,2}.npz` | `prA/prP/prS`(53,554,9) | — | **官方测试集概率，已消耗的 SEALED，本轮禁用** |

## 3 缺失清单

| 缺失项 | 用途 | 是否存在替代 |
|---|---|---|
| `A_skill` 逐（折,种子）离折**逐帧后验** | 重新解码 | 无。s4 只落盘 `seg_f1` 与逐情节 F1 |
| `probe_noctx` 逐（折,种子）离折**逐帧后验** | 重新解码 | 无。同上 |
| A/P 的逐（折,种子）**解码标签序列** | 直接比较 | 无 |
| A/P 的**编码器权重**（GRU/probe 检查点） | 重算后验 | 无 `.pt/.pth` 落盘 |
| 产出上述分数的**模型文件哈希** | 溯源 | 仅有代码与协议哈希，无模型哈希 |

缺失的原因有代码级证据，不是"没找到"：

- `dev_context_increment_v1/run_s4.py` 在内存里算 `prA`（第 176 行）与 `prP`（第 203 行），
  交给 `arm_from_emission` 后只把分数写进 `s4_results.jsonl`（记录字段仅 `diag/arms/conf/ep_f1/ep_f1t`）。
- 项目自己的记录已写明：`dev_episode_decode_v1/E0E3_REPORT.md` §3「`probe_noctx` 的发射未缓存，本轮无法直接测」。
- 唯一含 `prA/prP` 的文件是 `dev_h9_v1/results/pred_seed*.npz`，属 37 个官方测试情节，本轮明确禁止访问。
  它也**不能**用训练集 in-sample 预测替代。

## 4 对齐与互斥核验（针对可用的 S 臂工件）

| 检查 | 结果 |
|---|---|
| 折数 | 17（`cache/fold_summary.json`） |
| `sf_fold{fi}.npz` 的 `test_frames` 与 `fold_context` 重新生成的索引 | 17/17 完全一致 |
| 训练行与**计分帧**相交 | 0（17 折全部 `tr_scored_intersection=0`） |
| 概率是否 in-sample | 否。`prep_cache.py` 的 `tr = ~is_bg & obj_label != o`，评价对象整体留出；SF 为确定性 LR，无种子维度 |
| 帧域 | `test_frames` 为该对象全部情节的所有帧（含背景与其他物体段），解码域与计分域不同，计分只用 `runs`（目标物体的非背景连续段） |

注意：`n_tr_test_overlap` 非零（如 BNC 139,295）是因为同一情节里可能同时含其他物体的段，
这些段属合法训练行；**计分帧与训练行相交为 0**，泄漏检查通过。

## 5 冻结 DEV 读出记录的复算（纯分数，不涉解码）

用 `s4_supp.jsonl` 的 `probe_noctx` 与 `s4_results.jsonl` 的 `A_skill` 的**臂级逐折 `seg_f1`** 相减：

| 量 | 复算值 | 论文/仓库引用值 |
|---|---|---|
| A_skill 17 折均值 | 0.720959 | 0.7210 |
| probe_noctx 17 折均值 | 0.738490 | 0.7385 |
| Δ = P − A（51 个折-种子单位） | **+0.017531**（+1.7531 pp） | +1.75 pp |
| Δ > 0 的单位数 | **44/51** | 44/51 |
| Δ 范围 | −2.08 pp … +6.25 pp | — |

复算逐位吻合，说明**评分记录本身是自洽的**，缺的只是概率。

## 6 两个决定性溯源结论

1. **冻结 DEV 解码用的是"桥接"矩阵，不是缺陷矩阵。** `run_r3.arm_from_emission → DC.score_arm →
   DC.decode_eps(..., ctx["A_o"])`，而 `A_o = trans_from_seqs(seqs_tr)` 的序列由 `tr`（`~is_bg`）
   构造，标签中不含 `-1`，因此 `-1` 负索引错误在 DEV 侧**不可能发生**。D1 用 `A_o` 重放
   17 折 SF，与冻结逐折值最大差 `0.0`，反向证明 DEV 用的就是这个估计器。
2. **冻结官方测试解码用的正是缺陷矩阵。** 从 `_crps_full_grid.npz` 的 DEV 标签独立重建
   `transition_matrix`（全部 111 情节、含 `-1` 时间线），与 `dev_h9_v1/results/h9_step2_seed{0,1,2}.json`
   中冻结的 `A_o` 比较：**max abs diff = 0.0（三个种子均逐位相同）**；与屏蔽版差 `0.320`，
   与桥接版差 `0.291`。该核对只用 DEV 标签与冻结清单，不读任何测试标签。

即：缺陷**只存在于确认（测试）通路**，DEV 探索结论不受它影响。

## 7 结论

`ARTIFACT_MISSING`（A/P）。按阶段 2 的停止规则，A/P 的真实数据敏感性分析就此停止；
可以继续的只有 S 臂的重放与对照，其结果在 `DEV_DECODER_SENSITIVITY.md` 中单列，**不得**当作 A/P 的答案。
