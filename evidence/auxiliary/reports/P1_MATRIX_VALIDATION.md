# P1 三种转移矩阵的实现验证

被测代码：`repo_publish/src/skillseg/decode.py`（sha256 `e02f950de2bd426f…`）、`pipeline.py`（`9fd272b0d1d44009…`），HEAD `a3a43bd`
测试文件：`t1_fhm_tests.py`｜`python -m pytest t1_fhm_tests.py -q` → **9 passed**

复用而非重跑的既有证据：`dev_decoder_audit_v1` 的 54 项全量测试、300 组随机用例逐位等价（`transition_matrix` / `prior_correct` / `class_weights` 与 v2.0.1 差异 0.0）、屏蔽版行归一 300/300、无背景时 `masked == frozen` 300/300。本轮不重复。

---

## 1. 三种矩阵的定义（本轮补上的两组回归测试）

| | 输入序列 | 触及背景的转移 | 跨背景桥接 |
|---|---|---|---|
| **F** `transition_matrix` | 全时间线（含 `-1`） | 按负索引计入最后一行/列 | 不适用（背景被当成一个"类"记到 Twist 上） |
| **H** `trans_bridged`（DEV 历史实现，仓库无此函数） | 逐 Episode 删背景后 | 不存在 | **会**：`0,-1,-1,1` 被记成 `0→1` |
| **M** `transition_matrix_masked` | 全时间线 | 整条跳过 | **不会** |

合成例（`LABELS = [0,0,-1,-1,1,1,-1,2,2 | 2,-1,0,0]`，两 Episode，α=0）：

| 量 | F | H | M |
|---|---|---|---|
| 计数总量 | 11（全部相邻对） | 7（删背景后 5+2） | 4（两端都有效） |
| `0→1` | 0（不存在相邻对） | **1**（跨背景桥接） | 0 |
| `0→2` | 1（`0→-1` 落到最后一列） | 0 | 0 |
| `2→1` | 1（`-1→1` 落到最后一行） | 0 | 0 |
| `2→2` | **4**（`(-1,-1)`、`(-1,2)`、`(2,2)`、`(2,-1)`） | 1 | 1 |
| 行归一 | 1.0 | 1.0 | 1.0 |

三条断言直接由实现与独立计数实现对照，`np.array_equal` 通过（不是"近似"）。

## 2. 官方入口不得静默切换

`test_official_entry_uses_frozen_estimator_only` 同时做四件事：

1. AST 扫描 `pipeline` 源码，取所有 `decode.<attr>(...)` 调用 ⇒ 必须含 `transition_matrix`、不得含 `transition_matrix_masked`；
2. 源码不得出现 `masked` / `bridged` / `trans_from`；
3. 运行时守卫：`pipeline` 模块命名空间里 `transition_matrix_masked` 不存在；
4. 源码中唯一一处转移估计必须写作 `decode.transition_matrix(`。

> 限制（如实记录）：这是**静态 + 命名空间**守卫，不是端到端行为测试。端到端需要一个 `Config` + 两个 split 目录，属仓库集成测试范围；本轮不引入数据依赖。上一轮审计用同样的 AST 方法确认过 `decode.*` 调用集合为 `{class_weights, decode_episodes, prior_correct, transition_matrix}`，本轮把该结论固化为测试。

## 3. 其余 5 项

| 测试 | 断言要点 |
|---|---|
| `test_frozen_estimator_documented_as_reproducing_the_study` | 文档必须保留"不要改行为"、“结果用的就是这个函数”、屏蔽版"绝不能被当作预注册解码器" |
| `test_three_estimators_coincide_when_no_background_is_present` | 无 `-1` 时 F ≡ M ≡ H（逐位相等） |
| `test_no_transition_across_episode_boundary` | 不跨 Episode 计数（否则会出现 `0→1`） |
| `test_masked_row_without_valid_mass_stays_finite` | 一行完全没有有效质量时置行和为 1，不产生 NaN |
| `test_contamination_grows_with_background_share` | 背景占比 1→4→8 帧，F 与 M 的 L1 差单调不减（机制检查，不是性能结论） |

## 4. 未修改任何实现

- `decode.py` / `pipeline.py` / `tests/` 未改动一行（`git status` 干净）。
- 测试放在审计目录，不自动并入仓库：并入需要在 `repo_publish/tests/` 增文件并改动仓库历史，属下一阶段（需授权）。
