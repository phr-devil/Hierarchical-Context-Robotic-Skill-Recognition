# P0 溯源：DEV 与 H9 为什么用了不同的转移矩阵

审查起点 `repo_publish` HEAD `a3a43bd`｜执行日 2026-11-19｜只读，无训练、无 SEALED
证据文件：`results/t0_provenance.json`（由 `t0_provenance.py` 生成，可复跑）

---

## 1. 判定

**`H9_PROTOCOL_STATUS = PROTOCOL_DEVIATION`**（口径级偏离；根因是冻结文本未界定"背景帧如何处理"，不是经授权的显式选择）。

一句话：**同一个估计函数、同一份代码，DEV 喂进去的是"已剔除背景的每折训练序列"，H9 喂进去的是"111 个 Episode 的全部帧"。** 后者让 `-1` 进入计数，NumPy 负索引把它落到最后一类（Twist）的行/列。事前没有任何文档授权"含背景帧"，事后也不能用新写的文档把这条偏离洗掉。

---

## 2. 证据链

### 2.1 估计器同源：计数循环逐字相同

| | 位置 | 计数循环 sha256（去空白/注释） |
|---|---|---|
| DEV | `dev_revalidation_v1/dev_common.py:115` `trans_from_seqs` | `a0f3df…`（见 JSON `function.counting_loop_sha_dev`） |
| H9 | `dev_h9_v1/h9_common.py:439` `trans_from` | 同值，`counting_loop_identical = true` |

两者的差别只在签名（DEV 版收 `D` 字典，H9 版收 `glab`/`K`）。核心四行完全一致：

```python
Amat = np.full((K, K), alpha)
for _, idxs in seqs:
    yy = glab[idxs]
    for a_, b_ in zip(yy[:-1], yy[1:]):
        Amat[int(a_), int(b_)] += 1      # a_/b_ = -1 → 最后一行/列
```

⇒ **不存在"两套实现"，也不存在代码被改过。** 差异只能来自喂入的索引。

### 2.2 调用点：唯一的实质差别

| | 代码 | 后果 |
|---|---|---|
| DEV | `tr = np.where((~is_bg) & (obj_label != o))[0]` → `seqs_tr` 只含 `tr` 内帧 → `A_o = trans_from_seqs(D, seqs_tr)` | 序列里没有 `-1`，**不可能触碰负索引** |
| H9 | `seqs_dev = [(k, v) for k, v in D["epi_sorted"].items()]` → `A_o = DC.trans_from_seqs(D, seqs_dev)` | 111 个 Episode 的**全部帧**（含背景）→ `-1` 参与计数 |

`epi_sorted` 的定义（`dev_common.py`）是"每个 Episode 的全部网格帧按时间排序（**含背景帧**）"，因此 H9 这一行等价于 `transition_matrix(全 111 条时间线)`。

### 2.3 数值：冻结的 `A_o` 就是 F，逐位相同

| 对照 | seed0 | seed1 | seed2 |
|---|---|---|---|
| 与 **F**（全时间线、`-1` 参与）的 max abs diff | **0.00e+00** | **0.00e+00** | **0.00e+00** |
| 与 **M**（同范围、跳过触及背景的转移） | 3.20e-01 | 3.20e-01 | 3.20e-01 |
| 与 **G**（同范围、先删背景再统计） | 2.91e-01 | 2.91e-01 | 2.91e-01 |
| 与 **H**（第 0 折，训练序列） | 2.79e-01 | 2.79e-01 | 2.79e-01 |

矩阵指纹：`F aee97a37e99801e1`｜`M 777ecfc9f659944f`｜`G e42ddb78c3579978`（sha256 前 16 位）。
`F` 与 `M` 的 Frobenius 距离 0.664，与 `G` 0.638；`M` 与 `G` 0.552。

### 2.4 污染的规模与落点

| 项 | 值 |
|---|---|
| 网格帧（111 Episode） | 185,451（其中背景 15,723，可评 169,728） |
| 相邻转移总数 | 185,340 |
| **触及背景的转移** | **23,263（12.6%）** |
| F 与 M 的行 L1 差（按类） | Twist **0.640**、Release **0.558**、Lift **0.533**，其余 0.055–0.163 |

对角（自环）对照说明了机制：

| 类 | F | M | G |
|---|---|---|---|
| Align | 0.965 | 1.000 | 0.965 |
| Grasp | 0.973 | 1.000 | 0.974 |
| Lift | 0.731 | 0.997 | 0.732 |
| Pull | 0.917 | 0.999 | 0.917 |
| Release | 0.719 | 0.997 | 0.721 |
| **Twist** | **0.679** | **0.999** | **0.970** |

- F 的 Twist 行：`Twist→Twist 0.679`，其余 0.321 被 `背景→某类` 混入（`Align 0.038 / Approach 0.073 / Grasp 0.071 / Lift 0.037 / Pull 0.032 / Release 0.059 …`）。
- F 的 Release/Lift 行同时被 `某类→背景` 抽走质量（落到最后一列）⇒ 自环被压低。
- M 的行几乎全是自环（0.995–1.000）：因为 9 类空间里没有"背景"这个状态，段内切换本来就稀少；**这是数据性质，不是新缺陷**。
- G（桥接）保留了真实的跨段转移（`Twist→Release 0.013`），但会把"背景两侧的两个技能"直接连起来。

---

## 3. 时间线与冻结文本

| 时间 | 事件 |
|---|---|
| 2026-11-04 15:39 | `CONFIRMATION_FREEZE.md`：定义 DEV 解码链"转移矩阵**每折** `trans_from_seqs`（Laplace α=1.0）" |
| 2026-11-10 13:10 / 13:21 | `dev_common.py` / `run_r3.py`：DEV 的 `fold_context` 剔背景后估计（= H） |
| 2026-11-11 18:33 / 18:35 | `h9_common.py` / `h9_step2_train_predict.py` 写好（实现先于文本锁定 5 分钟） |
| 2026-11-11 18:40 | `SPEC.md` + `H9_PREREG_REV1.md` 锁定；`SPEC.sha256` 同时写入 |
| 2026-11-11 19:13 | 第一个 `pred_seed0.npz` 落地（含 `A_o`） |

冻结文本原文（三处，全文只有这三处提到 A_o）：

- `CONFIRMATION_FREEZE.md:L50`：`转移矩阵每折 trans_from_seqs（Laplace α=1.0，…）；按完整 Episode 时间轴解码`
- `H9_PREREG_REV1.md:L19`：`| 后处理 | prior_correct(cw_dev) + A_o(DEV 全序列, α=1) + viterbi_lag(3) | **不变** |`
- `SPEC.md:L131`：`A_o：由 DEV 全部 111 条序列算（Laplace α=1）`

三处都只界定了**参数**（α）、**范围**（全部 111 条 / 每折）与**"不变"**，
**没有任何一处说背景帧参与或不参与**（`grep "含背景|剔除背景|背景帧.*转移"` 在 H9 前全部文档中零命中）。

同时：`SPEC.md` 的冻结哈希表只覆盖网格、概率、对象表，**没有冻结 `A_o` 本身的摘要**（`pre_run_a_o_digest_frozen = false`），因此事前也没有任何机制能在开跑前发现"这个 `A_o` 与 DEV 的不同"。

---

## 4. 为什么不是另外两个标签

**不是 `PRESPECIFIED_F`。** F 从未被写进任何事前文档：没有"含背景帧"的表述，没有 `A_o` 摘要，也没有一段"我们决定改用全帧估计"的记录。H9 前的三处文本都在描述 DEV 的对象（"每折"、"不变"），把它们读成"授权 F"需要额外假设。

**不是 `PROVENANCE_UNRESOLVED`。** 机制已经完全可核验：同源函数、两处调用点、逐位复现的冻结 `A_o`、12.6% 的触及率、行/列落点全部对得上。不确定的只有"当时是否有意"，而这不影响"实际执行与冻结参照不同"这一事实。

**是 `PROTOCOL_DEVIATION`（口径级）。** 冻结参照对象是 DEV 的 `A_o`（每折、背景已剔除、桥接），实际执行的是全局、全帧（含 `-1`）估计。偏离的**根因**是 SPEC 把"每折"推广到"全部 111 条序列"时，只写了 Episode 范围、没写帧范围——一个可以在文本层面就避免的欠定义（specification gap）。据此登记，不据此重写协议。

---

## 5. 这条偏离在仓库里的位置

`repo_publish` 的复现入口复刻的正是 F，不是 H：

```
src/skillseg/pipeline.py: transition = decode.transition_matrix(dev_grid.label, dev_sequences, cfg.n_skills)
src/skillseg/decode.py   : transition_matrix(...)  # 文档明写"报告的结果用的就是这个函数，不要改"
```

`decode.py` 的 AST 调用集合为 `{class_weights, decode_episodes, prior_correct, transition_matrix}`，`transition_matrix_masked` 不在其中；`pipeline.py` 全文无 `masked`/`bridged`/`trans_from`。因此：

| 路径 | 应使用的矩阵 | 本轮处置 |
|---|---|---|
| 复现冻结 H9 端点（`paper_results.json`、`decision_record.json`、`scripts/20`、`scripts/30`、v2.0.0/v2.0.1 说明） | **F** | 保留，不动 |
| 新的 DEV 敏感性分析、方法学讨论、未来研究 | **M（主）/ G（对照）** | 本轮新增，与 F 并列报告 |
| 历史 DEV 数字（+1.75 / +1.92） | **H**（每折、桥接） | 原样保留，标注口径 |

---

## 6. 本轮的边界

- 未重训、未调参、未新增种子、未读取或解码 37 个官方测试 Episode。
- 未改动 `dev_h9_v1/results/*`、`_crps_full_grid.npz`、`repo_publish` 任何文件（工作树干净，HEAD 仍为 `a3a43bd`）。
- 本报告只登记历史事实；任何"协议本来就允许 F"的补写都属于事后改写，不在本轮授权内。
