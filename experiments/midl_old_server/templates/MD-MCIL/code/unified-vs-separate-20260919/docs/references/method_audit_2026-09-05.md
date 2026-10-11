# MD-MCIL (RE-MCIL) 持续学习对比方法验收审计

**审计日期**：2026-09-05
**审计对象**：`/Users/liujiaxu/RE-MCIL`，分支 `md/integration`，commit `3146f6d`（工作区 clean）
**审计模式**：只读。未修改任何源码、未创建任何 commit、未下载任何数据集、未运行真实大规模训练。
**审计者**：Claude（Opus 5）

## 审计执行环境说明（影响证据可信度，先声明）

- 源码、git 状态、文档、配置：**直接在本机 `/Users/liujiaxu/RE-MCIL` 上只读读取**。
- 行为测试：本机的 device shell 没有安装 torch，因此把 `src/`、`tests/`、`configs/`、`pyproject.toml` 的 112 个文件**复制到隔离沙箱**运行，本机仓库未被写入、未产生 `__pycache__`、未产生 `.pytest_cache`。
- 沙箱环境：Python 3.11 + **torch 2.14.0**（比项目 `requires torch>=2.2` 新很多；下文凡是"实测"结论都在这个版本上取得，正式实验前应在目标 torch 版本上复跑一次）。
- 审计前后 `git status --short` / `git diff --stat` 均为空（唯一输出是沙箱挂载导致的 `.git/index.lock` 无法 unlink 的 warning，不是仓库改动）。

**重要事实修正**：任务提示里给的 worktree 列表已经过期。

- `/Users/liujiaxu/cil-worktrees/{vanilla,er,lwf,ewc,mas,derpp,integration}` 全部停在 **2026-08 的 `baseline/*` 旧协议分支**（旧的两阶段实现，含 `derpp_buffer.py`、`er_buffer.py`、`ewc_state.py`、`mas_state.py` 等已废弃模块）。
- 当前真正在用的是 **`md/*` 分支族**，且 `md/integration`（= 主目录 checkout）已经合并了全部六个方法。`git diff md/integration md/<method> -- src` 只在 `src/remcil/methods/__init__.py`（re-export 列表）和 `docs/` 上有差异，`src` 的算法实现完全一致。

→ **本轮审计以 `md/integration` 为准**。cil-worktrees 里的东西不要再作为审计对象，也不要再往里合并（见 §8 修复顺序第 0 步）。

---

## 1. Executive verdict

### 1.1 当前代码能否开始正式 benchmark 训练？

**不能立即开始，但距离很近。** 协议层、模型层、公平性层的质量明显高于一般 baseline 仓库的水平，六个经典方法的算法本体没有发现"改变机制本质"的错误。阻塞项集中在**数据接入、超参标定、真实规模的工程可行性**三处，全部是 P0：

| # | 阻塞项 | 性质 |
|---|---|---|
| **B1** | 没有任何真实数据 adapter。`RunPlan.build_provider()` 只接受 `provider == "synthetic"`，其他一律 raise。CheXpert / CT-RATE 的 manifest 读取、DICOM/NIfTI 预处理、患者级划分全部不存在。 | D（缺失） |
| **B2** | ER / DER++ 未实现 `state_version()`，replay buffer 被**内联嵌入每个 epoch 的 resume checkpoint**。在 frozen architecture 下 capacity=500 的 buffer 是 1.5–2.8 GB（一条 3D 记录 5.62 MB），于是每个 epoch 要多写 ~3 GB 并伴随同量级 `torch.save` 内存尖峰——这正是 D-D10 已经为 EWC/MAS 修掉、但**没有为 ER/DER++ 修**的那个失败模式。 | P0 工程 |
| **B3** | **EWC 在出厂配置 λ=1 下实测无效**。三阶段 synthetic 跑，EWC 的 extra term 是 `2.8e-06 … 2.4e-05`，而 current loss 是 `0.54 … 0.70`——相差 4–5 个数量级。主表若照这个配置跑出来，会得到"EWC ≈ Vanilla"这个**由超参标度造成的伪结论**。MAS（extra ≈ 1.9e-03 … 1.3e-02，约 current 的 0.3%–2%）同样偏弱。 | P0 科学 |
| **B4** | **没有 dev 通路，也没有超参选择协议**。`DEV_SPLIT` 常量在 `data/batch.py:34` 定义后，`src/` 里再无任何使用；`StageDataProvider` 只有 `train_datasets()` 和 `eval_loaders()`，后者 `split="test"`（`data_provider.py:116-136`）。协议 JSON 里声明了 `*_dev` manifest 但没人读。按现状调 λ/β 只能在 test 上调 → 主表不公平且不可辩护。 | P0 公平性 |
| **B5** | CUDA / AMP / DDP / gradient accumulation **完全不存在**。`RunConfig.device` 只是一个字符串，`model.to(device)` 之外没有任何加速器路径；没有 `autocast`、没有 `GradScaler`、没有 `DistributedDataParallel`、没有 `accumulation_steps`。静态调用链审查结果是干净的（见 §5 device 部分），但"CPU 测试通过"确实不等于"GPU 可跑"，而 GPU 路径目前**一行代码都没有**。 | D（缺失） |

除此之外还有 4 条 P1（见 §5），不阻塞启动但会影响论文陈述的正确性。

### 1.2 是否支持新的三阶段 mixed-dimensional 协议？

**是，完全支持，而且是 config 驱动的。** 已验证：

- `protocol.py` 支持任意阶段数、任意每阶段类别数、任意源数；`global_classes` 必须等于各阶段 `introduced_classes` 的顺序拼接（append-only），因此累计 head 合法性是结构性保证而非约定。
- 实测三阶段 6→12→18 端到端跑通（六个方法各跑一次，见 §1.4）；17 类配置 `md_mcil_v0.1_17class.json`（T2 只引入 5 类）同样合法，**没有任何地方硬编码 18**。
- 全仓库搜索 `old5` / `new13` / `5_to_18` / `T0_to_T1` / `num_old_classes` / `num_new_classes` / `current_is_3d` / `replay_is_2d` / `stage == 1`：**`src/` 与 `tests/` 内零命中**；仅有的两处命中在 `docs/migration/stage0_summary.md`（记录"这些硬编码并不存在"的说明）里，不进入任何调用链。
- `model.forward(x)` 只接受一个张量，tokenizer 由 `x.ndim` 选择（`models/model.py:38-45`）；`tests/core/test_model.py:43-59` 用 `inspect.signature` 断言 `forward` 参数里没有 `task_id/stage_id/dataset_name/domain_id/modality`。
- 每个 update 同时含 2D 与 3D micro-batch，`L = w_2d·L_2d + w_3d·L_3d`（`training/engine.py:154-228`），权重来自协议 `source_sampling.loss_weights`（0.5/0.5），一次 backward、一次 step（`engine.py:283-284`）。

**旧假设已全部失效，代码里也确实没有残留。** 这一项是 PASS。

### 1.3 六个经典方法哪些可以保留原名？

| 方法 | 主表可用名称 | 必须披露的适配 |
|---|---|---|
| **Vanilla** | **Vanilla**（控制条件，非论文方法） | fresh optimizer/scheduler per stage；head 组 weight decay = 0 |
| **LwF** | **LwF**（可保留） | ① 多标签逐类 Bernoulli KD 替代 softmax KD；② 无 T² 因子；③ **缺少论文/官方实现的 warm-up 阶段**（新增） |
| **EWC** | **EWC (empirical diagonal Fisher, multi-anchor)** | estimator 必须写明是 empirical 而非 true Fisher；multi-anchor 而非 online EWC；`(λ/2)` 形式（mammoth 用的是无 1/2 的形式，λ 相差 2 倍，不能直接搬数值） |
| **MAS** | **MAS**（可保留，逐样本、无 1/2、累积 Ω、最近 anchor，与作者代码一致） | 双源 Ω 按协议 loss weight 加权合并 |
| **ER** | **ER (with disclosed adaptations)** | ① 加性 `L_cur + β·L_replay` 而非 canonical 的拼接单一 loss（**已在 er.md 披露**）；② **replay 仅从严格早于当前阶段的样本中抽取**，而 mammoth ER 会重放当前任务样本（**未披露，且 er.md 现在的措辞把它说成"更忠实"，需要改**）；③ 每个 storage unit 只在首次遇见时入 reservoir（**未披露**） |
| **DER++** | **DER++ (with disclosed adaptations)** | ① 目标函数、两路独立抽样、pre-update encounter-time logits **都是 canonical 的**（这点做对了，比旧实现好很多）；② 但 **stored logits 全部来自该阶段第 1 个 epoch**（写入只发生在首次遇见），多 epoch 训练下这与"沿真实训练轨迹产生"有系统性偏差；③ dark/label 抽样同样限制在严格更早阶段 |

**没有任何一个方法需要判定为 C（Material deviation）**。ER 和 DER++ 的两条"仅重放更早阶段"+"仅首次写入"是同一个共享核心策略（`memory/reservoir.py`）导致的，按你的要求归类为 **shared-core issue**，不重复计为两个 bug。

### 1.4 是否存在会让主表不公平或结论无效的问题？

**存在三条，都可修：**

1. **B3（λ 未标定）** —— 会直接产生无效结论。实测证据在 §5 F-3。
2. **B4（无 dev 集）** —— 调参只能落在 test 上，reviewer 一定会问。
3. **F-6（LwF 独有地消耗全局 torch RNG）** —— 目前无害（dropout=0、无 augmentation、data order 与 buffer 都用局部 generator），但**一旦启用 dropout>0 或加入数据增强，LwF 就会拿到与其他五个方法不同的随机流**，而现有退化测试**抓不到**（λ=0 时 LwF 根本不加载 teacher，所以退化测试恒过）。这是一个必须现在就堵上的定时炸弹。

已经验证成立的公平性（正面结论）：六个方法**共享同一个 `config_sha256`、同一个 `protocol_sha256`、同一个 `architecture_sha256`、同一个 per-stage optimizer step 数、以及 bit-identical 的 T0 canonical model hash**，且 T1/T2 全部不同（即每个机制确实在起作用）。实测输出见 §3。

---

## 2. Repository inventory

| Method | Path | Branch | Commit | Clean? | Entrypoint | Tests | Paper / Official repo |
|---|---|---|---|---|---|---|---|
| （核心） | `/Users/liujiaxu/RE-MCIL` | `md/integration` | `3146f6d` | ✅ clean | `python -m remcil.cli.run --plan ... --method ...` | `tests/core/` (37 文件) + `tests/integration/` | — |
| Vanilla | 同上 `src/remcil/methods/vanilla.py` | `md/vanilla` `e4e4712`（已并入 integration） | — | ✅ | `configs/methods/vanilla.json` | `tests/methods/test_vanilla.py`（20 用例） | 无（控制条件） |
| ER | `src/remcil/methods/er.py` | `md/er` `c1c5351` | — | ✅ | `configs/methods/er.json` | `tests/methods/test_er.py`（28） | Chaudhry et al. 2019, arXiv:1902.10486；官方 `facebookresearch/agem`（已 vendor 到 `third_party/reference_repos/agem`）；实现参照 `third_party/reference_repos/mammoth@e75a491` `models/er.py` |
| DER++ | `src/remcil/methods/derpp.py` | `md/derpp` `50031b9` | — | ✅ | `configs/methods/derpp.json` | `test_derpp.py`（31）+ `tests/integration/test_cross_method.py` | Buzzega et al., NeurIPS 2020；`aimagelab/mammoth@e75a491` `models/derpp.py`（已 vendor） |
| LwF | `src/remcil/methods/lwf.py` | `md/lwf` `73a237a` | — | ✅ | `configs/methods/lwf.json` | `test_lwf.py`（35） | Li & Hoiem, ECCV 2016 / TPAMI；官方 `lizhitwo/LearningWithoutForgetting`（已 vendor，MATLAB）；`mammoth/models/lwf.py`（已 vendor） |
| EWC | `src/remcil/methods/ewc.py` | `md/ewc` `f074a42` | — | ✅ | `configs/methods/ewc.json` | `test_ewc.py`（29）+ `tests/core/test_estimate.py` | Kirkpatrick et al., PNAS 2017；无官方分类实现，交叉参考 `third_party/reference_repos/overcoming-catastrophic`、`avalanche@eb075be`、`mammoth/models/ewc_on.py`（均已 vendor） |
| MAS | `src/remcil/methods/mas.py` | `md/mas` `51fe4fe` | — | ✅ | `configs/methods/mas.json` | `test_mas.py`（25） | Aljundi et al., ECCV 2018；官方 `rahafaljundi/MAS-Memory-Aware-Synapses`（已 vendor，代码行号被直接引用在 docstring 里） |
| RCLP | — | — | — | — | **未实现** | — | Ceccon et al., WACV 2025；`reference_sources.yaml:117` 登记为 `planned_not_cloned` |
| CRCL | — | — | — | — | **未实现** | — | MICCAI 2025；`reference_sources.yaml:132` 登记为 `planned_not_cloned` |
| CCSI / DynaMMo / ACL / GC2 | — | — | — | — | **未实现** | — | `docs/references/stage0_repository_audit.md:222` 登记 |
| RA-LDL | — | — | — | — | **未实现，也未登记** | — | ICLR 2026, `CUHK-BMEAI/RA-LDL` —— 建议补进 `reference_sources.yaml` |

**过期 worktree（不参与本次审计，建议清理）**：`/Users/liujiaxu/cil-worktrees/{vanilla,er,lwf,ewc,mas,derpp,integration}`，分别指向 `baseline/*` 与 `integration/baselines`（2026-08-19～27），实现的是**已废弃的两阶段协议**。`git worktree list` 在主仓库里把它们全部标为 `prunable`。

---

## 3. Protocol compliance matrix

图例：✅ 满足并有证据；⚠️ 满足但有需披露的适配；❌ 不满足 / 缺失；— 不适用。
所有"共享核心"行对六个方法是同一份代码，因此结论一致。

| Requirement | Vanilla | ER | LwF | EWC | MAS | DER++ | Evidence |
|---|:--:|:--:|:--:|:--:|:--:|:--:|---|
| 任意阶段数（非只有 T0→T1） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `protocol.py:697-803` 校验；`runner.py:666-670` 遍历 `spec.stage_names`；实测三阶段跑通 |
| 每步同时含 2D + 3D current batch | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `engine.py:172-213` 按协议源顺序各 forward 一次；`test_training_engine.py:97` |
| 测试期无 task/stage/dataset ID | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `model.py:52` 只收 `x`；`predictions.py:112` 只调 `model(batch.x)`；`test_model.py:43` |
| 共享 backbone + 单一累计 head（非双专家） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `model.py:29-36` 单个 `PlainViTBackbone` + 单个 `ExpandableMultiLabelHead`；`test_model.py:31,36,91,105` 用 forward hook 证明两条路径命中同一对象 |
| shared disease 共用同一 head row | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 全局类别表唯一索引（`protocol.py:294-296`）；`shared_class_indices` (`protocol.py:534-541`) 由"被多源监督"推出，不新建类别 |
| masked BCE（有效标签归一化，masked 梯度严格为 0） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `losses/masked_bce.py:47-55` 分母是 `mask.sum()`；`test_training_engine.py:290` `test_masked_head_rows_receive_exactly_zero_gradient` |
| old/future/unknown 一律 mask，不当阴性 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `data/labels.py:119-149`：超出 `(stage, source)` scope 的观测被强制 `target=0, valid=False`；`assert_supervision_scope` (`batch.py:319-344`) 在每步作为 guard 运行 |
| 2D/3D 分别归一化后 0.5/0.5 组合（大源不隐式支配） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `engine.py:201-203`；`test_training_engine.py:105` |
| head 扩展由协议驱动（无硬编码） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `stage_transition.py:28-38` 读 `spec.cumulative_head_size`；`head.py:51-79` append-only，旧行 bitwise 保留 |
| checkpoint 生命周期（读上阶段 / 存本阶段 / 拒绝错配） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `checkpoint.py:570-723` 校验 protocol hash / architecture hash / model_state hash / stage-head 一致性；`assert_legal_stage_transition:256-275` 只允许 t→t+1 |
| checkpoint 内含 protocol/ontology/manifest hash + stage | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `checkpoint.py:360-403`：`protocol_snapshot`（全量快照，不是路径）、`protocol_sha256`、`data_manifest_sha256`、`architecture_sha256`、`current_stage(_index)`、`seen_class_indices` |
| resume 与不中断训练等价 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `test_runner.py:241` `test_a_crashed_and_restarted_stage_reproduces_the_uninterrupted_one`（实测通过）；RNG/optimizer/scheduler 全部还原（`checkpoint.py:522-549`） |
| 跨阶段方法状态持久化 | — | ⚠️ | — | ⚠️ | ⚠️ | ⚠️ | canonical checkpoint **刻意不带** method state（`checkpoint.py:450-474`）。阶段间崩溃时靠"重放上一阶段的 resume checkpoint 并重跑 `on_stage_end`"恢复，语义正确但 EWC/MAS 会重跑一整轮 Fisher/Ω 估计（见 F-7） |
| 每方法 optimizer step 数相同 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `runner.py:630` 契约值 `steps_per_epoch × epochs`；实测六方法均为 `[8,8,8]`；`test_cross_method.py:192` |
| 同一初始化 / 同一 T0 模型 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 实测六方法 T0 canonical hash 全部 = `39f79c1e70fb…`；`test_cross_method.py:213` |
| replay/buffer 不含 dev/test | — | ✅ | — | — | — | ✅ | `memory/record.py:64-68` 在**记录本身**上强制 `split == "train"`；`test_er.py:164` |
| 真实 CLI / entrypoint | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `src/remcil/cli/run.py`（`--plan/--method/--run-id/--output-dir/--device/--dry-run/--force/--no-resume/--list-methods`）；`tests/integration/test_cli.py` |
| 真实 dataset / manifest adapter | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | `runner.py:762-778` 只接受 `provider == "synthetic"`；`data/manifest.py` 只做**字节级 hash 绑定**，不解析任何列 |
| CUDA / AMP / DDP | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | 全仓库无 `autocast` / `GradScaler` / `DistributedDataParallel` / `accumulation`；`device` 仅一个字符串 |
| Evaluation（累计类、维度平衡、forgetting） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `evaluation/aggregate.py:87-150` 每个全局类计一次、shared 类取跨源均值；`runner.py:646-650` 非首阶段必须产出 forgetting，否则 raise |

---

## 4. Paper fidelity matrix

| Method | Core mechanism（论文定义） | Preserved? | Necessary adaptation（B） | Material deviation（C） | Verdict |
|---|---|:--:|---|---|---|
| **Vanilla** | 无机制：只在当前阶段数据上训练 | ✅ A | 无（每阶段重建 optimizer/scheduler；head 组 wd=0，属公共公平策略） | 无 | **PASS** |
| **ER** | 固定总预算 reservoir；在线写入；replay 与 current **拼接后一次 loss** | ⚠️ | ① pooled masked BCE ≡ 拼接（`losses/pooled.py` 有恒等式证明与测试）；② 加性 `L_cur+β·L_rep`；③ 抽样限于更早阶段；④ 每 storage unit 只写一次 | 无（机制本质未变） | **PASS WITH DISCLOSED ADAPTATIONS**（②已披露，③④需补披露） |
| **LwF** | 阶段开始冻结上一模型作 teacher；在**当前数据**上对旧类蒸馏；含 warm-up 阶段 | ⚠️ | ① 逐类 Bernoulli KD（多标签强制）；② 无 T²（论文未强制）；③ **无 warm-up** | 无 | **PASS WITH DISCLOSED ADAPTATIONS**（③需补披露） |
| **EWC** | 保存历史参数 anchor + 对角 Fisher；`(λ/2)ΣF(θ−θ*)²` | ✅ A/B | ① empirical diagonal Fisher（用训练用的 masked BCE 作被微分标量）；② multi-anchor（三阶段推荐形式，你的规范明确允许）；③ 双源按协议权重加权 | 无 | **PASS WITH DISCLOSED ADAPTATIONS** |
| **MAS** | `Ω += \|∂‖f(x)‖²/∂θ\|` 逐样本；累积 Ω；最近 anchor；**无 1/2** | ✅ A | 双源按协议权重加权 | 无 | **PASS**（可无限定写 MAS） |
| **DER++** | buffer 存 input+label+**遭遇时 pre-update raw logits**；两路独立抽样；`L=L_cur+αL_dark+βL_lab` | ✅ A（目标函数与 logit 来源）/ ⚠️（抽样域与写入时机） | ① masked MSE（跨阶段 head 宽度不同，必须掩码）；② logits pad 到全局宽度 + validity mask；③ 抽样限于更早阶段；④ logits 只在首次遇见时写入 → **全部来自该阶段第 1 个 epoch** | 无（**旧实现的两个致命错误——阶段末用 final model 统一补算 logits、把 objective 改成加权平均——都已修正**） | **PASS WITH DISCLOSED ADAPTATIONS**（③④需补披露；若 `epochs_per_stage` 很大，④ 应在附录量化） |

---

## 5. Detailed findings

### 归类：Shared-core issues（一次修，六个方法同时受益）

---

#### **F-1 · P0 · shared-core（影响 ER、DER++）· 等级 D**
**ER / DER++ 未实现 `state_version()`，整个 replay buffer 被内联写进每个 epoch 的 resume checkpoint**

- 文件：
  - `/Users/liujiaxu/RE-MCIL/src/remcil/methods/er.py:281-282`（`state_dict()` 返回 `{"memory": self.memory.state_dict(), ...}`，**无 `state_version` override**）
  - `/Users/liujiaxu/RE-MCIL/src/remcil/methods/derpp.py:412-413`（同上）
  - `/Users/liujiaxu/RE-MCIL/src/remcil/memory/reservoir.py:363-377`（`state_dict()` 里 `"records": [r.to_state() for r in self._records]`，即**原始输入张量**）
  - `/Users/liujiaxu/RE-MCIL/src/remcil/training/runner.py:446-480`（`_method_state_for_resume`：`state_version() is None` → 走"内联嵌入"的老路径）
- 调用链：`ContinualRunner.run_stage` → 每 epoch → `_method_state_for_resume(stage)` → `self.method.state_version()` 返回 `None` → `save_resume_checkpoint(..., method_state=<整个 buffer>)` → `checkpoint.py:358` `_to_cpu(dict(method_state))` → `torch.save`。
- 依据：项目自己的 `docs/DESIGN_DECISIONS.md` D-D10 与 `docs/migration/smoke_real_architecture.md` "Finding 1"：这条规则是为 EWC/MAS 建立的，**ER/DER++ 从未接上**。
- 当前行为（实测 + 算术）：frozen architecture 下一条 3D 记录 `1×112×112×112 float32 = 5.62 MB`，一条 2D 记录 `1×224×224 float32 = 0.20 MB`。`configs/methods/er.json` 与 `derpp.json` 的 `capacity = 500`：
  - 全 3D：**2.81 GB**；半/半：**1.46 GB**。
  - resume checkpoint 本体（model + AdamW 两个 moment）已实测为 **1.066 GB**（我复现出 `resume_T0.pt = 1,066,035,723 B`）。
  - → ER/DER++ 的 resume checkpoint 会达到 **2.5–3.9 GB，每个 epoch 重写一次**，并在 `torch.save` 时产生同量级内存尖峰。
- 影响：这就是会杀死正式 GPU run 的那件事。EWC/MAS 在 8 GB 容器里已经被 OOM 杀过（我复现：`oom-kill … anon-rss:6,063,828kB`，`Killed process python3`，发生在 T2）；ER/DER++ 的 buffer 内联会把同样的尖峰搬到另外两个方法上，且**每 epoch 一次**而不是每阶段一次。
- 推荐修复方向：给 `ER` / `DERPP` 实现 `state_version()`（例如返回 `self.memory.n_seen`，或一个每次 `observe` 递增的计数器），使 buffer 走 `save_method_state()` 的独立文件路径。注意 buffer **每步都在变**，所以 version 每步都会变，独立文件仍然会每 epoch 写一次——因此第二步是：把 `MemoryRecord.x` 的存储做成**引用式**（存 `sample_id` + 从 manifest 重读），或至少支持 `uint8` / 压缩存储。这一条要和 §8 第 4 步（ER replay 数据流）一起做。
- 是否改变方法名称：**否**。纯工程。

---

#### **F-2 · P0 · shared-core（影响全部六个方法）· 等级 D**
**没有真实数据 adapter；`dev` split 在整个 `src/` 里从未被使用**

- 文件：
  - `/Users/liujiaxu/RE-MCIL/src/remcil/training/runner.py:762-778`（`build_provider`：`if provider != "synthetic": raise RunnerError`）
  - `/Users/liujiaxu/RE-MCIL/src/remcil/training/data_provider.py:27-41`（`StageDataProvider` 接口只有 `train_datasets` / `eval_loaders`）
  - `/Users/liujiaxu/RE-MCIL/src/remcil/training/data_provider.py:116-136`（`eval_loaders` 构造 `split="test"` 的 dataset）
  - `/Users/liujiaxu/RE-MCIL/src/remcil/data/batch.py:34`（`DEV_SPLIT = "dev"` 定义后，`src/` 内除 `__init__` 再导出外零使用）
  - `/Users/liujiaxu/RE-MCIL/src/remcil/data/manifest.py`（只做文件字节 sha256 绑定，`declared_manifests` / `verify_binding` / `assert_binding_frozen`，**不解析任何列**）
- 依据：协议 `configs/protocols/md_mcil_v0.1.json` 的 `data_binding.manifest_sha256` 声明了 `chexpert_t{0,1,2}_dev`、`ctrate_t{0,1,2}_dev` 共 6 个 dev manifest，全部为 `""`（未冻结），且没有任何代码会读它们。
- 当前行为：正式 run 只能用合成数据；任何超参选择都没有合法落点。
- 影响：**B4 公平性阻塞**。λ_ewc / λ_mas / λ_old / β / α / capacity 都必须调，而调参集不存在。如果在 test 上调，主表全部结论作废；如果不调，见 F-3。
- 推荐修复方向：`StageDataProvider` 增加第三个方法 `dev_loaders(stage)`；`ContinualRunner` 在每阶段末额外产出一份 dev 报告（不参与 `_history` 的 forgetting 计算，或单独一条 history）。超参选择协议写死为"在 T0（或 T0+T1）的 dev 上选，一次选定后对全部阶段与全部方法冻结"，并写进 DESIGN_DECISIONS。
- 是否改变方法名称：否。

---

### 方法级 findings

---

#### **F-3 · P0 · EWC（次要影响 MAS）· 等级 B（实现正确）/ 出厂配置无效**
**λ=1 下 EWC 的惩罚项比当前损失小 4–5 个数量级，实测等价于 Vanilla**

- 文件：`/Users/liujiaxu/RE-MCIL/configs/methods/ewc.json`（`"lambda_ewc": 1.0`）、`configs/methods/mas.json`（`"lambda_mas": 1.0`）
- 调用链：`EWC.extra_loss` (`methods/ewc.py:278-287`) → `quadratic_penalty(model, entries, half=True)` (`regularization/importance.py:274-338`) → `λ · 0.5 · Σ F_i (θ_i−θ*_i)²`。
- 依据：Kirkpatrick et al. 未给出适用于本目标函数的 λ；mammoth `models/ewc_on.py:68` 的惩罚梯度是 `e_lambda * 2 * fish * (θ−θ*)`，即 **无 1/2 的 `e_lambda·F·Δ²`**，因此 mammoth 的 λ 与本仓库的 λ 之间还差 2 倍——published λ 更不能直接搬。项目自己的 `docs/methods/ewc.md:128-131` 已经写了"shipped value is a starting point, not a result"。
- **当前行为（本轮实测，`configs/core/synthetic_3stage_run.json`，lr=1e-2，8 steps/stage）**——`objective_mean − current_loss_mean` 即 extra term：

  | 方法 | T1 ep0 | T1 ep1 | T2 ep0 | T2 ep1 | current loss 量级 |
  |---|---|---|---|---|---|
  | ER | 5.43e-01 | 5.13e-01 | 5.45e-01 | 5.34e-01 | ~0.54–0.70 |
  | LwF | 6.92e-01 | 6.92e-01 | 6.92e-01 | 6.92e-01 | ~0.54–0.70 |
  | DER++ | 3.11e-01 | 3.16e-01 | 3.02e-01 | 3.15e-01 | ~0.54–0.70 |
  | **MAS** | 1.87e-03 | 5.44e-03 | 4.43e-03 | 1.31e-02 | ~0.54–0.70 |
  | **EWC** | **2.80e-06** | **8.08e-06** | **1.39e-05** | **2.44e-05** | ~0.54–0.70 |

  相应地，EWC 的 stage 报告数字与 Vanilla **在小数点后 4 位上完全相同**（T1: mAUPRC 0.5937 / old 0.5357 / forgetting 0.0286，两者逐位一致；T2 同样一致）。模型 hash 不同（`194c757e20ed` vs `c94449569ed0`），所以机制"在跑"，但效应低于任何有意义的精度。
- 影响：主表会写出"EWC 不能缓解遗忘"，而这实际上是 λ 标度的产物，不是方法的性质。这是**结论无效级**的问题。同时 ER/LwF 的另一端也值得注意：`β=1` 时 replay 项 ≈ 0.54，与整个 current loss（0.54–0.70）几乎相当；`λ_old=1, T=2` 时 KD 项 ≈ 0.69，**大于** current loss。也就是说六个方法的正则强度目前分布在 `1e-5 … 1e+0` 七个数量级上，完全没有可比性。
- 推荐修复方向：在 dev 集上对每个方法做**同规格**的 λ/β/α 扫描（例如每个方法各 5 个对数刻度点，用同一个选择准则：dev 上的 old-new harmonic mean 或 cumulative mAUPRC），把选中的值和整个扫描网格都写进论文附录。在此之前不要跑主表。
- 是否改变方法名称：否，但**必须在正文披露 λ 的选择方式**。

---

#### **F-4 · P1 · ER + DER++（shared-core）· 等级 B（需补披露）**
**replay 抽样被限制在"严格早于当前阶段"的记录上，与 mammoth 的 canonical 行为不同；而 `er.md` 的措辞把它说成"更忠实"**

- 文件：`/Users/liujiaxu/RE-MCIL/src/remcil/memory/reservoir.py:303-317`（`eligible_indices`：`if spec.stage_index(record.source_stage) < limit`）
- 调用链：`ER.extra_loss:233-238` / `DERPP.extra_loss:318-323,347-351` → `ReservoirMemory.draw` → `eligible_indices`。
- 依据：`third_party/reference_repos/mammoth/models/er.py:50-66` —— `get_data` 在 `add_data` 之前调用，但 buffer 里**已经含有本 task 早前 step 写入的样本**，所以 canonical ER 确实会重放当前任务的数据；`models/derpp.py:34-58` 同理。
- 当前行为：本实现的 replay 永远只含历史阶段样本。这在 MD-MCIL 协议下是一个**合理且更严格**的选择（它保证 replay 不会绕过"旧标签必须 mask"的规则），但它**不是** canonical ER/DER++ 的行为，会系统性降低 replay 的样本多样性、并使第一个阶段完全没有 replay。
- 影响：主表里的 ER/DER++ 数字不能直接与文献中的 ER/DER++ 数字比较；且 `docs/methods/er.md:36-43` 现在的措辞（"the online property is recovered without any risk of replaying current-stage data, and the method can be reported as plain **ER**"）会让读者以为这是忠实实现，而实际上是一个协议级偏离。
- 推荐修复方向：**不改代码**（这个策略是对的）。改 `docs/methods/er.md` 与 `derpp.md` 的 "Disclosed adaptations" 段落，明确写"replay 抽样域被限制为严格早于当前阶段的记录，这与 mammoth 参考实现不同"，并在论文方法节写一句。
- 是否改变方法名称：ER 从 "plain ER" 降级为 **"ER (disclosed adaptations)"**；DER++ 同。

---

#### **F-5 · P1 · DER++（shared-core 写入策略）· 等级 B（需补披露）**
**每个 storage unit 只在首次遇见时写入 reservoir，导致该阶段的 stored logits 全部来自第 1 个 epoch**

- 文件：
  - `/Users/liujiaxu/RE-MCIL/src/remcil/memory/reservoir.py:283-300`（`observe_if_new` / `observe_all_new`：`if self.has_observed(record.sample_id): return False`）
  - `/Users/liujiaxu/RE-MCIL/src/remcil/methods/derpp.py:373-409`（`post_step` 每步调用 `observe_all_new`）
- 依据：`mammoth/utils/buffer.py:447-477` 的 `add_data` **每步无条件调用**，`num_seen_examples` 对同一样本在不同 epoch 会重复计数，因此 canonical DER++ 的 buffer logits 会被后期 epoch 的更新版本覆盖，"沿真实训练轨迹产生"是分布在整个 task 上的。
- 当前行为：`epochs_per_stage = E` 时，某阶段所有入库记录的 logits 都是该阶段 epoch 0 的模型输出。E 越大，dark target 与"该阶段学到的知识"越脱节。
- 正面确认（做对的部分）：logits 确实是 **pre-update、encounter-time、沿训练轨迹**的——`engine.py:286-287` 在 `optimizer.step()` **之后**才调 `post_step`，而 `current.source_logits(source)` 持有的是 step 之前那次 forward 的张量；`tests/core/test_training_engine.py:380` `test_current_logits_stay_pre_update_inside_the_post_step_hook` 与 `tests/methods/test_derpp.py:198,226` (`test_stored_logits_are_the_pre_update_outputs`、`test_stored_logits_differ_from_the_stage_final_logits`) 都在断言这一点，且实测通过。**旧实现"阶段末用 final model 统一补算"的错误已彻底修掉**，主表可以写 DER++ 而不是 DER++-CF。
- 关于"logit recorder 开关是否改变 T0 轨迹"：本实现**没有独立的 recorder**——logits 是共享 engine 本来就要产生的张量，DER++ 只是读它并 `detach().clone().cpu()`；写入用的是局部 `torch.Generator`（`reservoir.py:184`），不消耗全局 RNG。因此"开关 recorder"在结构上不可能改变轨迹。`test_derpp.py:381,386` 用 `capacity=0` 与 `α=β=0` 复现控制条件的 model hash，实测通过。**这一项 PASS。**
- 影响：中等。多 epoch 时 dark target 偏"早"，会低估 DER++ 的效果。
- 推荐修复方向：二选一——(a) 保持现状并在附录披露，同时报告 `epochs_per_stage`；(b) 增加一个 `refresh_logits` 开关允许每 epoch 覆盖已存记录的 logits（更接近 canonical），作为消融。倾向 (a)，因为 (b) 会破坏 reservoir "每单元入流一次"的均匀性论证。
- 是否改变方法名称：否，但必须披露。

---

#### **F-6 · P1 · LwF · 等级 B（潜在公平性缺陷）**
**LwF 在每个阶段开始时构造 teacher 模型，独占地消耗全局 torch RNG；现有退化测试结构性地抓不到**

- 文件：
  - `/Users/liujiaxu/RE-MCIL/src/remcil/methods/lwf.py:224-229`（`load_frozen_snapshot(...)`）
  - `/Users/liujiaxu/RE-MCIL/src/remcil/training/snapshot.py:109`（→ `load_checkpoint`）
  - `/Users/liujiaxu/RE-MCIL/src/remcil/training/checkpoint.py:622`（`model = REMCILModel(config, num_classes=...)`，`nn.Conv2d/Conv3d/Linear/LayerNorm/MultiheadAttention` 的 `reset_parameters` 与 `nn.init.normal_(pos_embed)` 全部走**全局** RNG）
- 实测证据（沙箱脚本）：
  ```
  global RNG advanced by loading a frozen teacher: True
    without load: [1.5410, -0.2934, -2.1788]
    after  load : [-0.1778, -0.8316,  2.4228]
  ```
  （对照：`expand_head` 也推进全局 RNG，但六个方法在同一处调用，属中性。）
- 当前为何无害：训练路径里目前没有任何全局-RNG 消费者——dropout 与 attention_dropout 在两份 run config 里都是 `0.0`；data order 用 `build_source_loader` 的显式 `torch.Generator`（`synthetic.py:292-293`，注释里明确说明了这一点）；reservoir/draw 用各自的局部 generator；**没有数据增强**。
- 为何是定时炸弹：
  1. `EncoderConfig.dropout` / `attention_dropout` 是**可配置的**（`models/config.py:42-43`），任何人调成 0.1，LwF 就会拿到与其余五个方法不同的 dropout mask 序列。
  2. 真实数据一定要加增强，而增强几乎必然是全局-RNG 消费者。
  3. 现有的退化测试 `test_lwf.py:510 test_zero_lambda_reproduces_the_control_run` **永远抓不到**：`lwf.py:215` 在 `lambda_old == 0` 时**直接 return，不加载 teacher**，所以退化路径根本不触发这次 RNG 消耗。
- 推荐修复方向：在 `load_frozen_snapshot`（或 `load_checkpoint` 里构造模型的那一段）外面包 `torch.random.fork_rng()`，与 `models/factory.py:72` 已经采用的做法一致。并补一个测试：`λ>0` 的 LwF 与 Vanilla 在 `dropout=0.1` 下必须在 T0（无 teacher 的阶段）产生 bit-identical 模型。
- 是否改变方法名称：否。

---

#### **F-7 · P2 · EWC / MAS · 等级 B**
**方法状态不进入 canonical checkpoint；阶段边界崩溃需要重跑整轮 importance 估计**

- 文件：`/Users/liujiaxu/RE-MCIL/src/remcil/training/checkpoint.py:450-474`（canonical 显式拒绝 `method_state`）；`runner.py:582-600`（resume checkpoint 在 epoch 循环内写）；`runner.py:602`（`on_stage_end` 在循环之后）。
- 当前行为：阶段 t 最后一个 epoch 的 resume checkpoint 写于 `on_stage_end` **之前**，因此不含阶段 t 的 Fisher/Ω。实测印证：`method_state_T0.pt` 只有 **1,629 B**（空 entries），而 `method_state_T1.pt` 是 **710,659,775 B**（1 个 entry = anchor+importance ≈ 2×88.8M×4B）。
- 正面结论：这**不会造成重复累加**。`ConsolidationState.add` (`importance.py:350-360`) 对同一 stage 的重复 entry 直接 raise；而由于 resume 状态是 `on_stage_end` 之前的快照，重启后重跑 `on_stage_end` 恰好补上缺失的那一条，语义正确。
- 影响：仅代价。真实规模下重跑一个阶段的 Fisher 是"每样本一次 forward + 一次 backward"的全量扫（`estimate.py:104-128`），在 CT-RATE 规模上是数小时。
- 推荐修复方向：在 `on_stage_end` 之后、写 canonical 之前，额外写一次 `method_state_<stage>.pt` + 一个轻量的 `stage_state_<stage>.json` 指针，让下一阶段可以直接加载。
- 是否改变方法名称：否。

---

#### **F-8 · P2 · LwF · 等级 B（需披露）**
**缺少论文与官方/参考实现中的 warm-up 阶段**

- 依据：`third_party/reference_repos/mammoth/models/lwf.py:41-50` 的 `begin_task` 在 `current_task > 0` 时先用 `SGD(self.net.classifier.parameters(), lr=...)` 跑满 `n_epochs` 只训练分类头，然后才进入正常训练；Li & Hoiem 原文同样描述了 warm-up step（先训新任务专属参数，冻结共享参数）。
- 当前行为：`lwf.py:200-239` 的 `on_stage_start` 只加载 teacher，无 warm-up。
- 为什么这个选择是对的：warm-up 会给 LwF 额外的 optimizer step，直接违反本 benchmark "所有方法同一 step 预算"的公平性不变量（`test_cross_method.py:192`）。所以**不建议加**。
- 推荐修复方向：不改代码，在 `docs/methods/lwf.md` 与论文里披露"为保证 step 预算相同，省略了原始 LwF 的 warm-up 阶段"。
- 是否改变方法名称：否（可继续写 LwF）。

---

#### **F-9 · P2 · shared-core · 等级 B**
**mixed loader 对两个源使用同一个 `data_order_seed`**

- 文件：`/Users/liujiaxu/RE-MCIL/src/remcil/training/runner.py:410-420`（`_build_loader` 传入单个 `data_order_seed=epoch_order_seed(base, epoch)`）→ `synthetic.py:385-394` 的 `_per_source` 把它复制给每个源。
- 依据：`synthetic.py:379-382` 的 docstring 自己写了"Per-source order seeds must differ from one another in practice; identical seeds are legal but make the two sources' visiting orders correlated."
- 影响：两个源样本数相同时，两条流的置换完全相同，2D 与 3D 的配对不是独立的。对结论影响很小，但既然文档已经点名，就应该落实。
- 推荐修复方向：`epoch_order_seed(base, epoch) + k*hash(source)` 之类的确定性派生。

---

#### **F-10 · P2 · shared-core / 协议设计 · 等级 B（风险提示，非 bug）**
**degenerate source 的权重不重归一化 + T2 的 2D 源只监督 1 个类别**

- 文件：`/Users/liujiaxu/RE-MCIL/src/remcil/training/engine.py:26-39`（契约说明）、`engine.py:188-199`（degenerate 源被记为 0 并**排除**出加权和，剩余权重**不重归一化**）。
- 协议事实：`configs/protocols/md_mcil_v0.1.json` 的 T2 里 `native_2d` 只监督 `["Consolidation"]` 一个类别。
- 当前行为：真实 CheXpert 数据上 Consolidation 大量是 uncertain/missing，因此 T2 的 2D micro-batch **有相当概率整批零有效标签**；此时该步的 current loss 只剩 `0.5·L_3d`，即整体损失幅度减半（而不是把 3D 权重提到 1.0）。
- 影响：T2 的有效学习率相对 T0/T1 系统性偏低，且逐 batch 抖动。这不是代码错误（是明确记录的设计），但需要在真实数据上度量 `degenerate_step_count`（stage report 已经在输出这个字段，`runner.py:299`），并在论文里报告。
- 推荐修复方向：暂不改。真实数据落地后先看 `degenerate_step_count`，如果 T2 的 2D 退化步比例过高，再讨论是否给 2D 源在 T2 多分配一个共享标签。

---

#### **F-11 · P2 · 文档/引用 · 等级 —**
**RA-LDL 未登记；RCLP/CRCL/CCSI 只登记未克隆**

- 文件：`/Users/liujiaxu/RE-MCIL/docs/references/reference_sources.yaml:117-150`（RCLP、CRCL、CCSI 均为 `status: planned_not_cloned`，`paper_title: null`）。
- RA-LDL（*Random Anchors with Low-rank Decorrelated Learning*, ICLR 2026, `CUHK-BMEAI/RA-LDL`）在整个仓库里**零命中**。
- 推荐：本轮不实现。先把 RA-LDL 补进 `reference_sources.yaml`，并把 `docs/DESIGN_DECISIONS.md:1129` 里那条"RCLP 全文 403 无法获取，其 label-selection / masking / metric 定义仍未核实"的 open question（O3）列为投稿前必须关闭项——RCLP 是最近邻工作，reviewer 一定会要求区分。

---

### 正面确认（审计中特别检查过、结论为 A 的项，列出以免后续重复审计）

| 检查项 | 结论 | 证据 |
|---|---|---|
| EWC Fisher 是 `mean(per-sample grad²)` 而非 `(mean grad)²` | ✅ A | `estimate.py:104-141` 逐样本 `torch.autograd.grad` 后 `transform=square_transform`；`tests/core/test_estimate.py:94 test_mean_of_squares_not_square_of_mean` 实测通过 |
| Fisher 只来自本阶段训练数据，不碰未来阶段/测试集 | ✅ A | `ewc.py:251` → `ctx.train_source_loaders()` → `runner.py:422-438` 只用 `provider.train_datasets(stage)` |
| Fisher 逐参数同形、非负、不会被后续阶段意外改写 | ✅ A | `ParameterImportance.__post_init__` (`importance.py:123-139`) 拒绝负值/需梯度张量；`ConsolidationState.add` 拒绝重复 stage |
| 无有效标签的样本被跳过而非计入 0 | ✅ A | `ewc.py:167-175` 返回 `None`；`estimate.py:111-113` 计入 `num_skipped` 且不进分母；`test_ewc.py:236` |
| 新 head row 在首次学习前 importance 为 0 / 不被惩罚 | ✅ A | `quadratic_penalty` (`importance.py:315-331`) 对 head 参数按 anchor 行数前缀切片；`test_ewc.py:269 test_it_leaves_newly_grown_head_rows_alone` |
| MAS Ω 不读 label、不读 valid mask | ✅ A | `mas.py:146-154` `squared_output_norm(logits, batch, index)` 显式忽略后两个参数；`test_mas.py:87 test_the_scalar_is_the_squared_output_norm_and_reads_no_label` |
| MAS 无 1/2、累积 Ω、最近 anchor | ✅ A | `mas.py:249` `half=False`；`accumulated_entry` (`importance.py:398-421`) 求和 Ω + 取最新 anchor；docstring 直接引用 `MAS_based_Training.py:80,610,625-638`；`test_mas.py:224,184,117` |
| MAS 窄 Ω 图零填充而非截断（保住上一阶段新类的 head row 重要性） | ✅ A | `accumulate_importance` (`importance.py:248-264`)；`test_mas.py:134` |
| importance / anchor 与模型 device 一致（不隐藏 per-step H2D 传输） | ✅ A | CPU 为规范存储，`on_stage_start` 每阶段 `.to(device)` 一次；`quadratic_penalty:307-312` **断言**设备一致而非静默搬运 |
| LwF teacher 是上一阶段 canonical checkpoint、eval、requires_grad=False、整阶段不变 | ✅ A | `snapshot.py:110-128` + `lwf.py:230-235`（还额外校验 teacher 的 `model_state_sha256` 等于 runner 声明的起始 checkpoint）；`on_stage_end:241-247` 复验；`test_lwf.py:198,229` |
| LwF teacher 与 student 吃同一个原生输入，2D 走 2D、3D 走 3D，且 student 无额外 forward | ✅ A | `lwf.py:264-274` 直接复用 `current.source_logits(source)`；`test_lwf.py:466,480` |
| LwF KD 对新类 logits 梯度为 0、对旧类有梯度 | ✅ A | `lwf.py:283` 只切 `student[:, :n_old]`；`test_lwf.py:348 test_distillation_gradient_touches_only_the_old_head_prefix` |
| LwF 每阶段更新 teacher（T1 结束后用 T1 snapshot 教 T2） | ✅ A | `lwf.py:223` `previous = ctx.spec.stage_names[ctx.stage_index - 1]`；`test_lwf.py:198 test_teacher_is_the_immediately_previous_stage_at_every_stage` |
| reservoir 是 textbook 版本，无 agem 的 off-by-one | ✅ A | `reservoir.py:259-269`（注释明确点名"Do not reproduce the off-by-one in the agem reference implementation"，`high = n_seen + 1`）；`test_memory.py:209 test_replacement_is_uniform_over_storage_units` |
| buffer 只含训练样本，且从记录自身证明而非靠调用方声明 | ✅ A | `record.py:64-68` + `assert_records_within_scope` (`record.py:221-247`) |
| buffer 跨阶段覆盖、2D/3D 都能存能放、按 rank 分组 forward 后合成一次 backward | ✅ A | `reservoir.py:354-360` 按 rank 分组；`er.py:246-262` / `derpp.py:301-370` 分组 forward 后 pooled；`engine.py:283` 单次 backward；`test_er.py:151,159,224` |
| DER++ 两路抽样独立（配置层强制不同 seed） | ✅ A | `derpp.py:190-195` 相同 seed 且 α>0 时直接 raise；`test_derpp.py:82,333` |
| DER++ α=0 时与 ER bit-identical | ✅ A | `tests/integration/test_cross_method.py:87 test_derpp_at_alpha_zero_is_er_bit_for_bit`（+ `:109` 的非平凡性对照、`:130` 的出厂配置 seed 对齐检查）；出厂配置里 `derpp.label_sample_seed = er.replay_sample_seed = 20270002` |
| 五个方法在退化设置下 bit-identical 复现控制条件 | ✅ A | `_method_harness.assert_reproduces_null_run` 比较 per-stage canonical `model_state_sha256`；`test_cross_method.py:162` 一次覆盖全部五个；`:168` 额外断言"退化设置就是文档里写的那个" |
| `weights_only=True` 加载、strict load、hash 端到端校验、拒绝错配 checkpoint | ✅ A | `checkpoint.py:592,625,627,642-656` |
| 真实架构（768/12/12、224²、112³、88.8M 参数）可端到端跑通 | ✅ 实测 | 沙箱内 `configs/runs/smoke_real_architecture.json` + vanilla：三阶段 head 6→12→18，**40 秒**完成，canonical 355 MB / resume 1.066 GB |

---

## 6. Method-by-method verdict

### Vanilla — **PASS**
- 主表可用原名：✅（作为 control condition，注明"非论文方法"）。
- 需披露：每阶段重建 optimizer/scheduler（不跨阶段继承 Adam 动量）；分类头参数组 `weight_decay = 0`（`optimizer.py:23-49`，公共策略，防止无梯度的旧 head row 因 decay 漂移——`test_vanilla.py:216 test_old_head_rows_do_not_move_after_their_stage` 与 `test_training_engine.py:310` 实测通过）。
- 上线阻塞：无（继承 B1/B4/B5）。
- 特别核查：**没有偷偷冻结**任何部分。`test_vanilla.py:199 test_both_tokenizers_train_at_every_stage` 实测通过；`optimizer._split_params` 只按 `requires_grad` 过滤，没有任何方法在公共框架里被冻结。

### ER — **PASS WITH DISCLOSED ADAPTATIONS**
- 主表可用原名：⚠️ 需写成 `ER†` 并在脚注/方法节列出 3 条适配（加性 β、抽样域限于更早阶段、每单元只写一次）。
- 需披露：F-4、F-5(④ 同源)、加性目标（已披露）。
- 上线阻塞：**F-1（buffer 内联进 resume checkpoint）是 P0**。
- 阶段式固定 buffer 的历史包袱已经解决：写入是在线的（`post_step` 每步 `observe_all_new`），不是旧实现的"阶段边界一次性冻结"。

### LwF — **PASS WITH DISCLOSED ADAPTATIONS**
- 主表可用原名：✅ 可写 LwF。
- 需披露：逐类 Bernoulli KD（必需适配）、无 T²、**无 warm-up**（F-8）、KD 项按协议 source weight 0.5/0.5 加权（`lwf.py:285`）。
- 上线阻塞：**F-6（全局 RNG 消耗）应在启用 dropout 或增强之前修掉**，否则会变成真实的不公平。
- 提醒：`docs/methods/lwf.md:143` 已经预警——teacher 在某个源上如果本身很弱，KD 信号就很弱，这是关于 benchmark 的结论而非 bug，报告时要连同 teacher 自己的分阶段分数一起给。

### EWC — **PASS WITH DISCLOSED ADAPTATIONS**
- 主表可用原名：⚠️ 建议写 **"EWC (empirical diagonal Fisher, multi-anchor)"**，正文或附录说明 estimator 与 anchor 策略。
- 需披露：empirical（观测标签的梯度）而非 true Fisher；`(λ/2)` 形式（与 mammoth 的无-1/2 形式差 2 倍）；multi-anchor `Σ_k Σ_i (λ/2) F_i^k (θ_i−θ_i^{*,k})²`；双源按协议 loss weight 合并 Fisher。
- 上线阻塞：**F-3（λ=1 实测无效）是 P0**；F-1 不适用；EWC/MAS 在真实架构 T2 的主存需求 ~5.4 GB（`docs/migration/smoke_real_architecture.md` Finding 2，本轮独立复现了 OOM），DDP 4 卡/节点约 23 GB 主存，需要在资源规划里预留。
- 解析式核查：`quadratic_penalty` 的表达式与梯度形式与 Kirkpatrick 公式一致（`0.5·Σ F·Δ²`，梯度 `F·Δ`）；`test_ewc.py:294 test_a_larger_lambda_stays_closer_to_the_previous_stage` 与 `tests/core/test_regularization.py` 覆盖了扰动行为。

### MAS — **PASS**
- 主表可用原名：✅ 可无限定写 MAS。这是六个里论文忠实度最高的一个——逐样本、`|∂‖f(x)‖²/∂θ|`、累积 Ω、最近 anchor、无 1/2，全部与作者代码一致，docstring 里直接给了作者代码行号。
- 需披露：双源 Ω 按协议 loss weight 合并（`mas.py:228-231`）。
- 上线阻塞：F-3 的次要影响（λ=1 时 extra ≈ current 的 0.3%–2%，偏弱但非无效）；主存需求同 EWC。

### DER++ — **PASS WITH DISCLOSED ADAPTATIONS**
- 主表可用原名：⚠️ 可以写 **DER++**（不再需要 DER++-CF），前提是披露 F-4/F-5。**旧审计判定的两个致命偏离（阶段末统一补算 logits、加权平均目标函数）都已修正并有测试证明。**
- 需披露：masked/pooled dark MSE、logits pad + validity mask（已披露）；**抽样域限于更早阶段**、**stored logits 全部来自阶段首个 epoch**（未披露，必须补）。
- 上线阻塞：**F-1 是 P0**。
- `β=0 → DER` 的退化：配置层允许（`beta=0` 合法），但**没有对应的测试**（`test_derpp.py` 有 `α=0→ER`、`α=β=0→control`，缺 `β=0→DER`）。见 §7。

### 先进医学方法（RCLP / RA-LDL / CRCL / CCSI / DynaMMo / ACL / GC2）— **NOT YET EVALUABLE**
- 全部**未实现**。`src/remcil/cli/registry.py:53-99` 的 REGISTRY 只有六个条目；`tests/integration/test_cli.py:76` 甚至有一个"注册表拒绝 `icarl`"的负例测试。
- 本轮按要求**不实现**，只报告状态。实现时按你的 §7 流程逐条走，特别注意它们对本 benchmark 的结构性冲突：RCLP 的 NIC scenario 与本协议的 supervision scope 不同；CRCL 依赖 pre-trained foundation model，与本项目 D-D7 的 from-scratch 初始化决定冲突（这是一个必须先解决的协议级问题，不能到实现阶段才发现）；RA-LDL 的 random anchors 可能依赖 task 边界信息。

---

## 7. Test adequacy report

**实测结果**：`pytest -q -p no:cacheprovider`（`PYTHONDONTWRITEBYTECODE=1`）→ **831 passed, 1 skipped, 310 subtests passed, 51.5 s**。唯一 skip 是 `tests/core/test_head_portability.py:78`（MPS 不可用）。测试前后仓库 `git status --short` 与 `git diff --stat` 均为空。

### 7.1 现有测试**确实证明**了什么（真正的论文忠实性/协议不变量验证）

这些不是自洽验证，它们锚定在外部定义或跨方法的结构性事实上：

- **退化等价性**：五个方法在退化设置下产生 **bit-identical 的 per-stage canonical model hash**（`_method_harness.py:121-178`）。这是最强的一类断言——它同时证明了"机制关掉时不触碰目标函数、数据顺序、更新次数"。
- **非平凡性对照**：`assert_differs_from_null_run`（`_method_harness.py:181-224`）+ `test_cross_method.py:227`，防止退化测试因"机制本来就是死的"而通过。
- **公平性锚点**：六方法共享 `config_sha256`、相同 step 数、bit-identical T0 模型（`test_cross_method.py:192,207,213`）。
- **估计器数学**：`test_estimate.py:94` 直接区分 `mean(g²)` 与 `(mean g)²`；`:126` 证明 2D 样本对 3D tokenizer 贡献恰好 0。
- **DER++ logit provenance**：`test_derpp.py:198`（pre-update）+ `:226`（与 stage-final 重算结果不同）——这两条直接对应你 §8.2 的要求，**已覆盖**。
- **恒等式而非约定**：`test_pooled_loss.py`（pooled ≡ 拼接）、`test_derpp.py:155`（pooled MSE ≡ 拼接 MSE）——把"我们为什么可以分 rank forward"变成可验证的算术事实。
- **与参考实现的对照**：MAS docstring 直接引用作者代码行号并由 `test_mas.py:224 test_carries_no_half` 固化；reservoir 的 off-by-one 由 `test_memory.py:209` 的均匀性统计固化。
- **协议不变量**：`test_model.py:43` 的 `inspect.signature` 断言（无 task/stage/dataset 参数）、`test_training_engine.py:290`（masked 梯度严格为 0）、`test_runner.py:241`（resume ≡ 不中断）。
- **属性而非实现**：`test_estimate.py:215,225,236,247,260`（估计过程不改模型、不碰 `.grad`、还原 train/eval 模式、与全局 RNG 无关）。

### 7.2 现有测试**没有证明**什么

1. **λ / β / α 的标度是否有意义** —— 测试全部是"机制在/不在"的二值判断，没有任何测试断言正则项与主损失处于可比量级。这就是 F-3 能溜过 831 个测试的原因。
2. **GPU / 多设备正确性** —— `test_device.py` 全部在 CPU 上（float32/float64），`test_head_portability.py` 的 MPS 部分被 skip。没有 CUDA 用例，没有 AMP 用例，没有 DDP 用例。
3. **真实数据路径** —— 没有 provider 就没有可测的东西。`data/manifest.py` 的绑定逻辑有测试（`test_manifest_binding.py`），但被绑定的 manifest 里有什么、怎么读，完全未定义。
4. **全局 RNG 消费的方法间对称性**（F-6）—— 见上，退化测试结构性地绕过了这条路径。
5. **与 mammoth/官方实现的数值对拍** —— 没有任何测试把本实现在一个受控 setting 下的输出与 vendored 参考实现的输出做比较。所有"忠实性"目前靠**代码阅读 + docstring 引用**支撑，不靠执行对拍。

### 7.3 哪些测试只是"对本项目自定义 specification 的自洽验证"

诚实地说，这类占比不高，但确实存在，主要是配置校验层：`test_ewc.py:56-79`、`test_mas.py:50-72`、`test_er.py:43-106`、`test_derpp.py:56-114`、`test_vanilla.py:26-73` 这一大批 "config 拒绝未知字段 / 缺失字段 / 错误 schema_version" 的用例——它们证明配置解析器符合自己的规格，与论文忠实性无关。同类的还有 `test_protocol.py` 的大部分（约 23 KB，几乎全是 spec 自校验）。这些是好的工程测试，只是不要在"方法忠实性"的语境下引用它们。

### 7.4 缺失的关键行为测试（建议补，按重要性排序）

| # | 缺失测试 | 对应 finding |
|---|---|---|
| T1 | **正则强度量级断言**：对每个方法，在固定 fixture 上断言 `extra_loss / current_loss` 落在某个声明区间内（例如 `[1e-3, 1e+1]`），否则失败并提示"λ 未标定" | F-3 |
| T2 | **LwF 在 `dropout>0` 下与 Vanilla 的 T0 bit-identical** | F-6 |
| T3 | **`β=0` 的 DER++ ≡ DER**（只有 dark 项）—— 目前缺这一条退化路径 | §6 DER++ |
| T4 | **交换 2D/3D micro-batch 的前向顺序不改变数学结果**（你 §8.1 明确要求，当前无对应用例；`test_training_engine.py:97` 只断言了顺序是协议顺序，没断言顺序无关性） | §8.1 |
| T5 | **ER 与 DER++ 在同一 reservoir seed 下选中相同 sample-ID 集合**（目前由 `test_cross_method.py:87` 的 bit-identical 间接覆盖，但没有直接断言 ID 集合，调试时不好定位） | §8.2 |
| T6 | **resume 后 method state 的 device 一致性**（EWC/MAS 从 CPU 文件恢复后再 `.to(device)` 的路径，在 CUDA 上没有覆盖） | F-1/B5 |
| T7 | **buffer 的字节预算断言**：`tensor_payload_bytes()` 已存在（`reservoir.py:230`），但没有测试在真实 shape 下断言它，也没有在 run manifest 里做上限校验 | F-1 |
| T8 | **与 vendored 参考实现的数值对拍**（至少 DER++ 的 dark 项与 mammoth `F.mse_loss` 在全有效掩码下相等——`test_derpp.py:119` 已做了一半，可扩展到端到端一步更新） | 7.2#5 |

---

## 8. Repair roadmap

**本轮不改代码。** 以下是建议的修复顺序，每一步给出改动范围、建议落地分支、验收测试、以及是否影响其他方法。

---

### 第 0 步 · 清理过期 worktree（5 分钟，零风险）
- **改动范围**：`git worktree prune`；或把 `/Users/liujiaxu/cil-worktrees/*` 重新指向 `md/*` 分支。
- **分支**：无（仓库管理）。
- **验收**：`git worktree list` 不再出现 `prunable`；`baseline/*` 分支保留为归档 tag。
- **影响其他方法**：无。**理由**：现在这些目录里放的是旧协议实现，任何人（包括未来的 agent）误改误读的成本很高。

---

### 第 1 步 · 公共协议与 device contract（P0，md/core）
- **改动范围**：
  1. `training/snapshot.py` / `training/checkpoint.py`：用 `torch.random.fork_rng()` 包住 checkpoint 加载时的模型构造（F-6）。
  2. `training/runner.py:410-420`：per-source 派生 `data_order_seed`（F-9）。
  3. 新增 CUDA/AMP 的 device contract 文档与 `assert_batch_ready` 在 autocast 下的 dtype 规则（为第 11 步铺路）。
- **分支**：`md/core`，之后 merge 进六个方法分支 + integration。
- **验收测试**：新增 T2、T4；现有 831 用例全绿；六方法 `stage_anchors` 与修改前对比（除 LwF 外应完全不变，LwF 的 T1/T2 会变，这是预期的）。
- **影响其他方法**：**是**，所有方法都要重新 merge core。因此必须放在最前面。

---

### 第 2 步 · checkpoint / stage lifecycle / 公平性（P0–P1，md/core）
- **改动范围**：
  1. `runner.py:602-614`：在 `on_stage_end` 之后、canonical 之前，把 method state 落一次盘 + 写 `stage_state_<stage>.json` 指针（F-7）。
  2. 新增 **正则强度量级检查**：在 stage report 里记录 `extra_loss / current_loss` 的 epoch 均值（`StepResult.extra_loss` 已有，只需汇总进 `EpochSummary`），并在 run manifest 里输出（支撑 F-3 的 λ 扫描）。
- **分支**：`md/core`。
- **验收测试**：T1、T6；`test_runner.py` 的 resume 系列全绿。
- **影响其他方法**：是（core 变更）。

---

### 第 3 步 · DER++ 方法身份（P1，md/derpp）
- **改动范围**：**只改文档**——`docs/methods/derpp.md` 的 "Disclosed adaptations" 增加两条（抽样域限于更早阶段；stored logits 全部来自阶段首个 epoch，并给出 `epochs_per_stage` 的影响说明）。可选：加 `refresh_logits` 开关作为消融（不建议在第一轮做）。
- **分支**：`md/derpp`。
- **验收测试**：T3（`β=0 → DER`）。
- **影响其他方法**：否。

---

### 第 4 步 · ER replay 数据流（P0，md/core + md/er + md/derpp）
- **改动范围**：
  1. `ER.state_version()` / `DERPP.state_version()`（F-1 第一层）。
  2. `memory/record.py` + `reservoir.py`：支持**引用式存储**（存 `sample_id`，取样时由 provider 重读）或 `uint8`/量化存储，把 buffer 的常驻与序列化体积压下来（F-1 第二层）。这一层必须等第 9 步的真实 dataset adapter 有雏形，因为"重读"需要一个可寻址的数据源——所以第 4 步的第 2 层可以推迟到第 9 步之后，第 1 层现在就能做。
  3. `docs/methods/er.md:36-48` 措辞修正（F-4）。
- **分支**：`state_version` 落在 `md/er` 与 `md/derpp`；record/reservoir 改动落在 `md/core`。
- **验收测试**：T7；`test_er.py` / `test_derpp.py` / `test_memory.py` 全绿；新增"resume checkpoint 体积上界"断言。
- **影响其他方法**：core 部分是（但只有两个 replay 方法真正使用）。

---

### 第 5 步 · EWC / MAS 多阶段 importance（P2，md/ewc + md/mas）
- **改动范围**：无算法改动。只需接入第 2 步的 stage-end 状态落盘，并在 `describe()` 里补 estimator 的正式名称字符串（供论文表格自动生成）。
- **分支**：`md/ewc`、`md/mas`。
- **验收测试**：现有用例；新增"阶段边界崩溃后不需要重算 Fisher"的用例。
- **影响其他方法**：否。

---

### 第 6 步 · LwF 多阶段 teacher（P2，md/lwf）
- **改动范围**：**只改文档**——`docs/methods/lwf.md` 补 warm-up 缺失的披露（F-8）。teacher 的多阶段逻辑本身已正确，无需改动。
- **分支**：`md/lwf`。
- **验收测试**：现有 35 个用例 + T2。
- **影响其他方法**：否。

---

### 第 7 步 · Vanilla（无改动）
- Vanilla 只需要在第 1/2 步的 core 变更后重新 merge 并复跑退化/公平性测试。它是所有 `assert_reproduces_null_run` 的基准，任何 core 改动都必须先确认 Vanilla 的 `stage_anchors` 行为符合预期。

---

### 第 8 步 · synthetic end-to-end CLI（已具备，仅需扩展）
- **现状**：CLI 已经真实可用（本轮实测六方法各跑一次三阶段 synthetic + vanilla/ewc 跑真实架构）。
- **改动范围**：加一个 `--sweep` 或外部脚本，支持"同一 plan × 一组 λ"的批量运行，输出汇总表——这是第 12 步 λ 标定的载体。
- **分支**：`md/integration`。

---

### 第 9 步 · 真实 dataset adapter（P0，新分支 `md/data`）
- **改动范围**：最大的一块。
  1. `StageDataProvider` 增加 `dev_loaders(stage)`（F-2）。
  2. 新增 `ManifestDataProvider`：读 `data_binding` 里声明并已冻结的 manifest（`data/manifest.py` 的绑定层已经就绪），按 `(source, stage, split)` 产出 `SyntheticSourceDataset` 同接口的 Dataset。
  3. CheXpert 2D 预处理（uncertainty policy 必须显式，并进 `label_version`）+ CT-RATE 3D 预处理（HU 窗、重采样到 112³、`preprocessing_version`）。
  4. `RunPlan.build_provider` 支持 `provider == "manifest"`。
  5. 正式 run preflight：调用 `assert_binding_frozen(spec)`，拒绝任何 `manifest_sha256 == ""`。
- **验收测试**：患者级不重叠（provenance 里 `patient_id` 已经存在，`test_batch.py` 有基础设施）；每个 `(stage, source)` 的有效标签统计与协议 scope 一致；buffer 不含 dev/test ID。
- **影响其他方法**：否（provider 是可插拔的），但**所有方法都依赖它才能跑正式实验**。

---

### 第 10 步 · 单卡 GPU smoke（P0）
- 用第 9 步的真实 adapter，在 1 张卡上跑 `epochs_per_stage=1`、每阶段几百样本的 smoke，六个方法各一次。
- **重点观察**：`degenerate_step_count`（F-10）、`extra_loss/current_loss` 比值（F-3）、ER/DER++ 的 resume checkpoint 体积（F-1）、EWC/MAS 的主存峰值（预期 ~5.4 GB + buffer）。
- **验收**：六方法 T0 canonical hash 仍然 bit-identical；step 数一致；显存/主存有余量。

---

### 第 11 步 · AMP / DDP（P1）
- **改动范围**：`engine.py` 加 `autocast` + `GradScaler`（注意：teacher 前向、Fisher/Ω 估计、dark target 建议保持 fp32——`estimate.py` 的逐样本 backward 在 fp16 下容易下溢，`quadratic_penalty` 的 `Δ²` 同理）；`runner.py` 加 DDP 包装与 rank-aware 的 checkpoint 写入（只 rank0 写）。
- **风险**：DDP 下 replay 的 rank 分组 forward 会导致各 rank 的 forward 次数不同 → `find_unused_parameters` 或手动 `no_sync`；这是个需要单独设计的问题，不要顺手做。
- **主存预算**：EWC/MAS 每 rank ~5.4 GB 主存，4 rank/节点 ≈ 23 GB（项目文档 R14 已记录）。

---

### 第 12 步 · λ / β / α 标定 → 正式实验（P0，必须在主表之前）
- 在第 9 步的 dev 集上，对六个方法做**同规格**扫描（每方法 5 个对数刻度点），选择准则事先写死并公开。
- 扫描完成后冻结超参，跑主表（多 seed）。
- **在此之前不要产出任何主表数字。**

---

## 附：本轮实测数据（可直接引用）

### A. 六方法三阶段 synthetic 端到端（`configs/core/synthetic_3stage_run.json`）

```
方法       config_sha256  protocol_sha  arch_sha      steps      T0 anchor      T1 anchor      T2 anchor
vanilla    40b7806a76b0   01bf181fc272  04893e00604b  [8,8,8]    39f79c1e70fb   c94449569ed0   6a7463c6ce17
er         40b7806a76b0   01bf181fc272  04893e00604b  [8,8,8]    39f79c1e70fb   f5630009259f   bf933997621f
derpp      40b7806a76b0   01bf181fc272  04893e00604b  [8,8,8]    39f79c1e70fb   02f1f6e89a9a   af84fa1a51ca
lwf        40b7806a76b0   01bf181fc272  04893e00604b  [8,8,8]    39f79c1e70fb   38cb8418425d   a49437a9db97
ewc        40b7806a76b0   01bf181fc272  04893e00604b  [8,8,8]    39f79c1e70fb   194c757e20ed   d4fbb7224bcf
mas        40b7806a76b0   01bf181fc272  04893e00604b  [8,8,8]    39f79c1e70fb   ed544a0ffe51   dd8d54b14852
```
→ 配置/协议/架构 hash 与 step 数全部一致；T0 bit-identical；T1/T2 全部不同。**公平性不变量成立。**

### B. 正则项量级（`objective_mean − current_loss_mean`）

见 §5 F-3 的表格。核心数字：EWC `2.8e-06 … 2.4e-05`，MAS `1.9e-03 … 1.3e-02`，DER++ `3.0e-01 … 3.2e-01`，ER `5.1e-01 … 5.5e-01`，LwF `6.9e-01`。

### C. 真实架构（frozen architecture）实测

- Vanilla 三阶段：**40.4 s**（CPU，2 训练样本/源/阶段），head 6→12→18，每阶段完整 stage report。
- canonical checkpoint：**355,333,809 B**；resume checkpoint：**1,066,035,723 B**；EWC 单条 consolidation entry：**710,659,775 B**。
- EWC 在 8 GB 容器中于 T2 被 OOM killer 杀死（`anon-rss: 6,063,828 kB`）——**独立复现了 `docs/migration/smoke_real_architecture.md` Finding 2**。

### D. 测试

- `831 passed, 1 skipped (MPS 不可用), 310 subtests passed, 51.5 s`（torch 2.14.0 / Python 3.11 / CPU）。
- 审计前后仓库无改动。
