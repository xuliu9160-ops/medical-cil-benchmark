# 基础持续学习基准与外部评价

本目录包含基础对比方法、数据预处理与划分、模型选择，以及 CheXpert/RAD 外部评价。项目入口：[Medical CIL Benchmark](https://github.com/xuliu9160-ops/medical-cil-benchmark)。

数据集下载入口见[数据说明](../../docs/datasets.md)，初始化与模型权重见[权重说明](../../docs/weights.md)。

代码依据最终 69 行/23 设置的多 seed 矩阵、MIDL 两轮验证及随后 CheXpert/RAD 实际评价定位。多 seed 目录沿用历史名称 `isbi_multiseed_20260928T034920Z`，不是另一个数据版本。主基准代码的 Git HEAD 与最终 RUN_CATALOG 所列提交核对一致；S-full 的 catalog 提交列原为 NA，保留实际源码和单独运行入口，不补造提交证据。`SOURCE_MAP.json` 是简短来源索引，`METHOD_CONFIG_MAP.json` 对应具体方法、seed、协议和配置。

## 1. 安装和路径

建议 Python 3.12。原环境精确列表在 `templates/MD-MCIL/environment/requirements.lock.txt` 与 `pip_freeze.txt`；它们是旧环境记录，不保证其他平台能安装相同 CUDA wheel。`requirements.txt` 列核心包，PyTorch 按目标机器选择适配版本。以下为迁移命令示例，**本次未安装新环境或验证完整实验运行**。

```bash
python3.12 -m venv /your/path/venv
source /your/path/venv/bin/activate
pip install -r requirements.txt
cp paths.example.json paths.local.json
# 编辑 paths.local.json 的所有 /replace 项，PYTHON 填目标 venv/bin/python。
python tools/materialize.py --config paths.local.json --output /your/path/midl-workspace
export W=/your/path/midl-workspace
export P="$W/MD-MCIL"
export M="$P/independent_runs/isbi_multiseed_20260928T034920Z"
export V="$W/midl_validation/20261005T012001Z"
export V2="$W/midl_validation_round2/20261006T142459Z"
export E="$W/chexpert_test_evaluation/20261008T000517Z"
export X="$W/chexpert_pool20_completion/20261008T011410Z"
export R="$W/rad_external_evaluation/20261008T151802Z"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

`templates/` 的 `@WORKSPACE@`、`@CACHE_ROOT@`、GPU UUID 等占位符是有意保留的配置项；先 materialize，再运行副本。输出必须是新目录。工具绑定数据软链接及本地 Python 解释器，不复制数据、不启动作业。不要将多个 `remcil` 版本同时安装在一个环境；按入口指定 `PYTHONPATH=<所选代码>/src`。历史脚本通过相对目录互相调用，保留此目录结构。路径模板修改只涉及定位，不改损失函数、数据选择或超参数。

`SHARED_STORAGE` 用于原预处理脚本的共享盘缓存限制；`CACHE_ROOT` 应放在本地快速存储。`CHEXPERT_ROOT` 是整个原 `data/CheXpert` 目录，`RAD_ROOT` 是 RAD 原始 npz/CSV 所在目录。`LICENSED_ROOT` 存受限元数据和历史绑定输入，结构见下一节。Git、文件 SHA、inode/mtime 与设备身份不具有跨机器不变性；历史 freeze/slot 中的这些值仅供追溯。迁移后重建绑定，不能把旧 GO/技术验收记录直接当作新环境验收。

## 2. 数据、原划分和预处理

须自行依原许可取得数据。本包没有原始影像/报告、真实患者标识、逐例标签/预测、权重或缓存。

- MIMIC-CXR-JPG **2.1.0**：PhysioNet 的 MIMIC-CXR-JPG；根目录保留 `files/pXX/pXXXXXXXX/sXXXXXXXX/*.jpg`，以及 `mimic-cxr-2.0.0-metadata.csv.gz`、`mimic-cxr-2.0.0-split.csv.gz`、`mimic-cxr-2.0.0-chexpert.csv.gz`。辅助专家标签使用 `mimic-cxr-2.1.0-test-set-labeled.csv`，不替代主 silver test。
- CT-RATE：HF `ibrahimhamamci/CT-RATE` 固定 revision **deeca4d89e9f978d4d1bccd88a55071ddbb146bb**。`CT_ROOT` 对应 source_media 的 `dataset`；`CT_METADATA_ROOT` 对应 source_metadata 的 `dataset`，保留原 metadata、multi_abnormality_labels 和重建目录结构。不要更新到另一个发布版本。
- CheXpert：Stanford CheXpert；validation 来自 `raw/chexpertchestxrays-u20210408/CheXpert-v1.0 batch 1 (validate & csv).zip`；独立 test 图像按 `test_assets/official_test_download/chexlocalize/CheXpert` 布局，医生标签由原 `rajpurkarlab/cheXpert-test-set-labels` 的 `groundtruth.csv` 提供。原标签 SHA 为 `307325997d3260cf2a08b7d6314bb5707391fa255cf83cd9427f6d49b15867c0`。保留官方 Study 键与 frontal/lateral 元数据。
- RAD-ChestCT：使用原 Zenodo 发布的 npz（key=`ct`）、标签/metadata/split/Extrema CSV 和发布 record JSON。获取代码在 `MD-MCIL/data/RAD-ChestCT/download_radchestct.py`，下载前须提供原 `radchestct_record.json`。原实验采用全部发布的 3630 次检查/3072 患者（官方 train/valid/test 合计），作为本项目外部数据，不能写成全部为官方 test。

类别映射、全局类序、阶段和按来源监督定义均在 `MD-MCIL/data/benchmark_*/protocol.json`、`label_mapping.yaml`。shared5 在 `independent_runs/shared5_three_stage_s2027_20260919_r1/data/`。`splits/index.json` 对应 **87 份冻结 manifest**；`.jsonl.gz` 按原顺序保存SHA256 成员键与 profile 序号，profiles 保存阶段、来源有效 mask、introduced mask、train supervision mask 和排除原因。只保存全表标签校验摘要，不发布逐例标签。

**重建必要输入**：经授权的原完整 candidate manifest（至少含 recipe 头部列出的原 ID、raw_path、标签向量、processed_path/checksum 及 QC），以及该输入版本的 protocol 类序。可使用已转移的 v0.1.1/v0.2.0 原 manifest；也可用原 metadata 与附带 builder 生成候选池。对在旧阶段过滤后遗漏的样本，必须使用完整候选池；不能用某一训练子集代替。v0.1.0 原 manifest 路径为 `LICENSED_ROOT/CIL/data/benchmark_v0.1.0/manifests`；旧 2D/CT cache journals 位于 `LICENSED_ROOT/historical_bindings/vanilla_pilot_20260909T033208Z/`。这些受限输入未放入包。**仅靠本包、没有合法原元数据/候选池，不能还原患者身份和标签。**

```bash
# 示例：恢复一份原 four-stage CT 训练划分，不重新抽样。
python tools/rebuild_split.py \
  --recipe splits/benchmark_v0.2.0/ctrate_t0_train.jsonl.gz \
  --candidates /licensed/candidate_manifests \
  --source-protocol /licensed/candidate_protocol.json \
  --output "$P/data/rebuilt_v020/manifests/ctrate_t0_train.parquet"
# 按 index.json 对所需协议的每份清单执行。缺行、冲突标签版本或全表标签摘要不同会拒绝。
# 完成全部 manifest 并核对缓存绑定后，为新的 Parquet 字节建立本地协议身份：
python tools/rebind_protocol.py --protocol "$P/data/benchmark_v0.2.0/protocol.json" \
  --manifests "$P/data/rebuilt_v020/manifests" --output "$P/data/rebuilt_v020/protocol.json"
```

患者级完整分配表另在 `splits/assignments/`，包括未最终纳入训练 manifest 的患者，原 fold/stage 未改变。取得合法原 patient ID 列后可直接恢复，不必重新调用 stratification：

```bash
python tools/rebuild_assignments.py \
  --recipe splits/assignments/benchmark_v0.2.0__ctrate_patient_fold_assignment.csv.gz \
  --source native_3d --patients-csv /licensed/ct_patient_ids.csv --id-column patient_id \
  --output /private/restored_ctrate_patient_fold_assignment.csv
```

重建只保证成员顺序、标签语义、阶段、mask 和排除规则；Parquet 库版本变化可能改变文件 SHA。processed_path/checksum 与 QC 来自受限候选池，迁移前需在候选池中改为本地路径并核对缓存。数据重建不会下载或转换影像。原分配和候选构造脚本如下，**供有完整原输入时按原版本恢复；不能为了方便重新随机划分**：

```bash
C="$P/code/four-stage"
python "$C/scripts/build_patient_splits.py" --mimic-root /data/mimic \
  --ctrate-metadata /data/ct_metadata --protocol "$P/data/benchmark_v0.1.1/protocol.json" \
  --label-mapping "$P/data/benchmark_v0.1.1/label_mapping.yaml" --out-dir /private/original_assignments
python "$C/scripts/build_manifests.py" --mimic-root /data/mimic \
  --ctrate-metadata /data/ct_metadata --ctrate-revision deeca4d89e9f978d4d1bccd88a55071ddbb146bb \
  --protocol "$P/data/benchmark_v0.1.1/protocol.json" --label-mapping "$P/data/benchmark_v0.1.1/label_mapping.yaml" \
  --assignments /private/original_assignments --absent-paths /private/original_absent_paths.txt \
  --mismatched-paths /private/original_mismatched_paths.txt \
  --out-dir /private/candidates --report /private/candidate_report.json
```

历史缺失/损坏图像清单也是受限输入；recipe 中的原排除标记已保留，不能按现在磁盘是否补齐图片而改成纳入。正式 v0.1.1 及后续版对原 10 个缺失 CXR 保留明确排除；早期 pilot 曾保留零输入并清监督 mask，不能用 pilot 行为替换正式版。v0.2.0 保留 T0、dev/silver-test 身份，只按原固定规则重分配其余训练阶段。MIMIC official split 及固定 dev 增补、CT official valid 作为 test 的规则在 `build_patient_splits.py`，seed=2027。

2D：PIL L、保纵横比双线性 resize、居中补 0 到 224²、uint8/255、mean=.5/std=.25。CT：原方向统一、HU/body bounding box、112³ resize、缓存 int16；模型入口转 FP32 并加 channel，不额外窗口归一化。原转换代码为 `historical/pilot`（当时生成已绑定像素）以及各正式版本的 `remcil/data` 与 `scripts/wp7_*`；不要将新预处理结果冒充旧缓存。

```bash
# 实际转换入口；本次未执行。须先获得完整原 manifest 和原始 CT。
python "$W/historical/pilot/scripts/wp7_convert_ct.py" \
  --manifest-dir /private/original_manifests --media-root /data/ct \
  --cache-dir /local/cache/ct --out-dir /private/conversion --tag full --workers 1
python "$C/scripts/wp7_build_2d_cache.py" --help
# 正式 release 采用 journals 绑定像素：build_release.py；四阶段：build_four_stage.py prepare / bind。
```

三组 CT 同内容异标签的已知例外保留，含 G1 的 train/dev 内容独立性限制；不合并患者、不删例、不改标签。`midl_validation/.../scripts/ct_*` 保存原调查逻辑；G1 dev 敏感性分析需受限 `ct_six_records.json`，缺失时原代码报告 WAITING_ASSET。无法从代码包推断真实患者重复原因。

## 3. 方法、协议和训练

| 用途 | 实际源码 | 配置/协议 |
|---|---|---|
| 四阶段 FT、ER、LwF、MAS、DER++ | `code/four-stage` | M/configs/*four*_{plan,method,job}.json；v0.2.0，6/4/4/4 |
| 正式 EWC、SI | `code/regularizer-mechanism-20260925` | `study=true`，EWC=10000、SI=1000；四阶段 |
| A-GEM、MIR、RCLP、RebLL、RL-DAM | `code/new-baselines-snapshot-20260919-r1` | M/configs 对应 method；原方法适配保留 |
| 三阶段 | `code/formal-readiness` | v0.1.1，6/6/6 |
| delayed/exposure 协议 | `code/cr-candidates` | v0.3.0_delayed / v0.3.0_exposure；不要混入取消的比较 |
| 五共享类 | `code/shared5_three_stage_s2027_20260919_r1` | shared5/data/protocol.json，三阶段 |
| Joint | `code/joint-references` | M/scripts/joint.py 与对应 *_job.json |
| S-full 独立来源模型 | `code/unified-vs-separate-20260919` + M/scripts/sfull*.py | M/configs/*Sfull*；候选数据 gz 用 prepare_sfull.py 从受限 manifest 生成 |
| MIDL 强度验证 | V/code/formal、V2/code/formal | V/configs 与 V2/configs/c_matrix.json；单独历史 runner |

表中 M/V/V2 使用上一节 shell 变量。所有既有方法保留独立实现，不统一改写。`RUN_CATALOG.csv`、`EXCLUDED_V2.json`、`REPLACEMENT_MAP.csv` 决定最终采用；早期 models.json 的旧计数或取消项不是最终论文矩阵。EWC 2027 采用 GPU1 修正版；MAS 三强度是正式 MAS λ=1/.5/.25，不是 compact/source 方法变体。

主设置：scratch shared ViT 768/12/12，2D/3D tokenizer patch16，224²/112³；FP32，无 AMP；batch 32/8，来源损失权重 .5/.5；AdamW lr=1e-4，主干 wd=.05/head wd=0，warmup=.1、min_lr_ratio=.1；10 epochs/stage，seed 2027/2028/2029。四阶段实际更新 9050/6040/6040/6040。LwF λ=1、T=2；MAS λ=1/.5/.25；ER/DER++ buffer500、replay4，DER++ α=β=.5。其余方法全部参数以对应 method JSON 为准。

**初始化权重来源**：无 ImageNet 或外部预训练。T0 是本项目固定 seed 从 scratch 训练的 9050 更新结果。历史共享 T0 不仅复用模型，还保留 ER/DER++ 的真实在线 memory/logits、SI 路径状态、MAS Ω/anchor、EWC Fisher；不能用裸 T0 模型替换完整状态。M/scripts/runtime.py 的 Collector、state_mode 与 runtime_mas_v2.py 保存实际继承逻辑。MIDL 低/高强度从本 seed 本家族完整 T0 继续，额外更新每条 18120。

若已有受限历史资产，按原 `*_job.json` 的 state_mode 使用原 runtime；如果从零训练，在所选历史实现中自然完成各自 T0，得到项目预训练权重和方法状态后再进行后续阶段。附带 `tools/run_method.py` 提供自然 T0 的薄入口，不更换模型/损失/训练引擎；它不是共享 T0 继承实验的已验证等价实现。

```bash
# 下例 MAS seed2028；其他方法须按 METHOD_CONFIG_MAP.json 同时换 code 和配置。
C="$P/code/four-stage"
PLAN="$M/configs/isbi_four_U_mas_all_s2028_plan.json"
METHOD="$M/configs/isbi_four_U_mas_all_s2028_method.json"
python tools/run_method.py --code "$C" --plan "$PLAN" --method-config "$METHOD" --describe
# 在本地 plan 副本中填写 rebuilt protocol/manifest/cache、全新 run_id/output_dir/release_freeze。
# 正式 runner 要求所选代码先进入本地 clean Git commit；不随包附送 .git，也不自动创建提交。
CUDA_VISIBLE_DEVICES=0 python tools/run_method.py --code "$C" --plan /your/local_plan.json --method-config "$METHOD" --freeze-only
CUDA_VISIBLE_DEVICES=0 python tools/run_method.py --code "$C" --plan /your/local_plan.json --method-config "$METHOD" --train

# 需要完整历史 T0/状态时的实际入口（先重新绑定本地身份；本次未运行）：
CUDA_VISIBLE_DEVICES=0 python "$M/scripts/runtime.py" "$M/configs/isbi_four_U_lwf_all_s2028_job.json" --prepare
CUDA_VISIBLE_DEVICES=0 python "$M/scripts/runtime.py" "$M/configs/isbi_four_U_lwf_all_s2028_job.json"
# MAS .25/.5 继承用 runtime_mas_v2.py；Joint 用 joint.py；S-full 用 sfull.py。
# 两轮新增强度原入口（需本地 T0/技术验收/冻结输入）：
python "$V/scripts/c_runtime.py" ewc_low_s2027
python "$V2/scripts/c_runtime.py" si_low_s2028
```

迁移后的 checkpoint 数值 hash 不承诺跨 GPU 相同。新训练产物应建立新运行身份，不能伪造旧 expected_model_hash、验收 PASS、科学 gate 或旧 freeze。

## 4. 内部评价和论文统计

阶段末固定预算 canonical checkpoint；无最佳 epoch、早停或 test 调参。训练 runner 保存内部 dev/test 阶段评价；已有 checkpoint 的独立评价入口：

```bash
PYTHONPATH="$C/src" python -m remcil.cli.evaluate --plan /your/local_plan.json \
  --run-directory /your/run --output-directory /your/new_eval --split test
PYTHONPATH="$C/src" python -m remcil.cli.evaluate --plan /your/local_plan.json \
  --run-directory /your/run --output-directory /your/new_dev_eval --split dev
```

原 14 池与扩展 20 池每个 seed 独立选择，Joint 不参与。主规则：最大 dev mAP；或在 dev Fws≤.02 中最大 dev mAP。敏感性 ε=.01/.03/.05。Fws 为 CM(T0)、PE(T2)×CXR/CT 四个有符号 AUROC 损失的最大值，不截断负值；平局按主目标、较小 Fws、稳定 config ID，容差 1e-12。完整规则在 V2/plan.json、scripts/analysis_core.py。C family gate 使用独立 reference→low→high 平局规则，门槛 .03，不能和模型选择混用。

主 mAP 先在疾病内平均合法来源，再疾病平均；AP-F 使用 14 个旧类历史最佳 AP。image/volume 是点估计单位；患者簇用于配对重采样。三 seed 先各自计算再均值/样本 SD(ddof=1)，不池化预测。阈值在各病种首次合法 dev 锁定（90%经验敏感度/Youden），外部不重新拟合。临床工作点、10 等宽 ECE、Brier、负翻转及双来源 Fws 均保留。

以下历史统计入口需要重新生成或私下转移的预测 parquet、metrics 和 asset_catalog。包内只带源码/配置/聚合阈值与选择锁，**不含逐患者预测**。历史脚本会校验文件身份，迁移后须重新绑定本地资产，不可仅改路径忽略内容。没有将这些命令标为本次已验证统计结果。

```bash
CUDA_VISIBLE_DEVICES='' python "$V/scripts/evaluate_a.py"
CUDA_VISIBLE_DEVICES='' python "$V2/scripts/selection_analysis.py" 14
CUDA_VISIBLE_DEVICES='' python "$V2/scripts/selection_analysis.py" 20
CUDA_VISIBLE_DEVICES='' python "$V2/scripts/paired_pairs.py" 14
CUDA_VISIBLE_DEVICES='' python "$V2/scripts/paired_pairs.py" 20
CUDA_VISIBLE_DEVICES='' python "$V2/scripts/family_pools.py"
CUDA_VISIBLE_DEVICES='' python "$V2/scripts/clinical.py" 20
CUDA_VISIBLE_DEVICES='' python "$V2/scripts/figures.py"
# 原矩阵汇总/原六个终点差 bootstrap（与后来的保持差 CI 定义不同）：
CUDA_VISIBLE_DEVICES='' python "$M/scripts/report_v2.py"
CUDA_VISIBLE_DEVICES='' python "$M/scripts/bootstrap_v2.py"
```

V2 主配对 CI 为 10000 次；同来源跨模型/阶段共享患者抽样权重，两来源独立抽样，每次重算 max。完整来源患者池包含目标标签全未知患者，评价仍按 mask 排除未知标签；保存的是最终修正实现。NO_FEASIBLE、INDETERMINATE/NA 不填零。

## 5. CheXpert 与 RAD 外部评价

保留 CheXpert preparation → test E → pool20 补充 X → RAD R 的实际依赖链，及各自 frozen model code。不是只复制项目根目录的老 evaluator。

CheXpert validation：202 frontal/200 study；独立 test：518 frontal/500 study/500 患者。同 study 每疾病 max 概率，五类固定 Lung Opacity/Cardiomegaly/Atelectasis/Pleural Effusion/Consolidation。validation/test 不混用。RAD SARLE 0 表示未抽取，不是医生确诊阴性；映射见 R/label_mapping.frozen.json，含有限部位的 opacity 操作性定义。RAD 数组已被上游截断 [-1000,1000]、0.8mm 插值；原下游 IPL→SAR 三轴翻转、body crop、112³、int16→FP32 保留。

```bash
# 原准备入口，仅读/生成当地受限映射；本次未执行。
CUDA_VISIBLE_DEVICES='' python "$V/scripts/prepare_b.py"
CUDA_VISIBLE_DEVICES='' python "$W/chexpert_asset_inventory/20261006T230945Z/audit.py"
CUDA_VISIBLE_DEVICES='' python "$W/chexpert_test_preparation/20261006T233406Z/src/prepare.py"
CUDA_VISIBLE_DEVICES='' python "$E/src/inputs.py"
# 必须先重建 private cohort/输入、模型槽、阈值关联、queue tasks 和本地技术验收/freeze。
# 正式入口示例；不得直接跳过 guard、沿用旧机器的验收标记：
CUDA_VISIBLE_DEVICES=GPU-YOUR-DEVICE python "$E/src/worker.py" infer 0
CUDA_VISIBLE_DEVICES='' python "$E/src/analyze.py"
CUDA_VISIBLE_DEVICES=GPU-YOUR-DEVICE python "$X/src/infer.py"
CUDA_VISIBLE_DEVICES='' python "$X/src/analyze.py"
CUDA_VISIBLE_DEVICES='' python "$R/src/prepare_assets.py"
CUDA_VISIBLE_DEVICES=GPU-YOUR-DEVICE python "$R/gpu_src/gpu_worker.py" infer 0
CUDA_VISIBLE_DEVICES='' python "$R/gpu_src/analyze_external.py"
```

这些是实际入口签名的迁移示例，不是一条命令即可从空目录复现的流水线。外部入口依赖的受限 records/studies/cohort、医生标签、npz/npy 缓存、checkpoint、原预测均未打包；原 prepare/freeze/CPU reference 脚本已带齐，技术验收与设备锁应在新环境按原逻辑建立。部分历史准备脚本还读取当时的身份索引或日志 SHA，若未转移这些私有输入会明确失败；应重新建立本地输入身份，不能虚构历史日志。RAD 复用 E/X 已完成的 CXR 预测来计算 CM/PE×CXR/CT 四格，不允许用另一个模型/病例集合替代。

## 6. 检查、许可与必要缺项

本次只检查文件、配置/引用、Python 语法、少量 CPU 入口与一份小划分重建；详见 `CHECKS.txt`。没有跑 pytest 全套、训练、大规模推理、GPU、完整历史审计或新环境复现。

必要外部输入：合法原 metadata/candidate manifest、原缺失图像清单或已冻结受限 release、像素缓存/原影像、完整 T0 方法状态与最终 checkpoint、逐例预测，以及迁移后重新绑定的身份/技术验收。包内散列划分不能反解患者 ID。原项目训练权重的生成方法在第 3 节；权重本体不交付。

保留原 `docs/references/reference_sources.yaml`、来源/适配说明和第三方 LICENSE/NOTICE；未复制未被运行时代码导入的大型参考仓库，也未给无明确许可的项目补造开源许可。新增移植工具与 README 不更改第三方许可。合并 GitHub 时保留这些声明，数据、缓存、权重和本地路径配置保持在仓库外。
