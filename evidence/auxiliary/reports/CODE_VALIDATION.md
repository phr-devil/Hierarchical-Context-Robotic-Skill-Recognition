# CODE_VALIDATION — 背景屏蔽转移矩阵实现核验

日期 2026-11-19｜审查起点 `a3a43bd`（`Document frozen decoder defect and add opt-in DEV-only masked estimator`）｜
环境 Python 3.13.14 / setuptools 78.1.0 / CPU｜目录 `dev_decoder_audit_v1/`（非冻结，未改仓库）

**结论：`CODE_VALIDATION=PASS`。**

---

## 1 实际执行的测试

| 命令 | 结果 |
|---|---|
| `pytest tests/test_decode.py -q` | **13 passed** |
| `pytest -q`（全量） | **54 passed**（v2.0.1 为 50，新增 4 项解码测试） |

未执行的测试不计入上述数字；本轮没有跳过项。

## 2 数值等价性（300 组随机用例 + 50 组先验用例）

脚本 `d0_code_check.py` 把 `v2.0.1` 的 `decode.py` 单独装载为旧模块，与新模块逐位比较。
随机用例覆盖 K∈[2,9]、序列数 1–4、每序列 2–60 帧、标签取自 `{-1,…,K-1}`、`alpha∈{0,0.5,1}`。

| 检查 | 结果 |
|---|---|
| `transition_matrix` 与 v2.0.1 逐位相同 | **300/300**，max abs diff **0.0** |
| `prior_correct` 与 v2.0.1 逐位相同 | **300/300**，max abs diff **0.0** |
| `class_weights` 与 v2.0.1 逐位相同 | **300/300** |
| 全标签合法时 `transition_matrix_masked` == `transition_matrix` | **300/300** |
| `transition_matrix_masked` 非负 | **300/300** |
| `transition_matrix_masked` 行归一（`alpha=0` 时零行保持零行） | **300/300** |
| `prior_correct` 与冻结 DEV 实现 `_crps_common.prior_correct` 一致 | **50/50**，max abs diff **0.0** |
| 背景间隔不被桥接（`[0,-1,1]` → 屏蔽版 `A[0,1]=0`） | True |
| 同一用例下旧版确实把 `(0→-1)` 记成 `(0→1)` | True |

## 3 默认路径仍是冻结解码器

对 `src/skillseg/pipeline.py` 做 AST 扫描，`decode.*` 的调用集合为：

```
['class_weights', 'decode_episodes', 'prior_correct', 'transition_matrix']
```

`transition_matrix_masked` **不在**其中；`transition_matrix` 位于第 104 行，输入是
`dev_grid.label`（含背景 `-1`）与全部开发情节序列，与冻结确认口径一致。`tests/test_protocol.py`、
`tests/test_pipeline.py` 均未引用屏蔽版本，不存在「测试悄悄切换默认解码器」的情况。

## 4 冻结件未被改动

`git diff --name-only v2.0.1 a3a43bd` 只涉及 7 个文件：
`README.md`、`REPRODUCIBILITY.md`、`docs/DECODER_SENSITIVITY.md`、`docs/PROTOCOL.md`、
`docs/SCORING.md`、`src/skillseg/decode.py`、`tests/test_decode.py`。
`results/` 与 `configs/` **零改动**；工作树在审查全程保持干净。

## 5 对新增测试本身的审查

覆盖到位的部分：`-1` 作为源与作为目标两个方向都被钉住（`test_background_label_lands_on_the_last_row`
同时断言 `t[2,2]` 与 `t[2,0]`）；屏蔽版双轴丢弃、无背景时与冻结版一致、越界标签不抛异常、
lag 提交完整性、情节独立解码、先验修正等价于「乘以类计数」。

发现的**遗漏（非错误）**，均不改变 PASS：

1. **没有守护默认路径的测试。** 现有测试只能证明屏蔽函数本身正确，不能防止有人在
   `pipeline.py` 里把 `transition_matrix` 换成 `transition_matrix_masked`。本轮用 AST 检查代替，
   未改仓库；若要长期防回归，应在 `tests/test_pipeline.py` 增加一条「默认路径只调用冻结估计器」的断言。
2. **只测单序列。** 屏蔽版在多序列下的行为（跨情节不做转移）由本轮 300 组随机用例覆盖，仓库内无对应用例。

未发现任何错误断言：`test_masked_transition_ignores_background_on_both_axes`、
`test_background_label_lands_on_the_last_row` 的期望值已逐项手算复核，与实现一致。

## 6 复现

```bash
cd D:/workbuddy-work/19/repo_publish && git show v2.0.1:src/skillseg/decode.py > ../dev_decoder_audit_v1/_decode_v2.0.1.py
cd ../dev_decoder_audit_v1 && python d0_code_check.py _decode_v2.0.1.py
```

输出：`results/d0_code_check.json`。
