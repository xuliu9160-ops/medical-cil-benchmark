# 参数高效适配与稳健性实验

本目录包含 adapter/prompt 方法、匹配 FT/MAS 参照，以及类别顺序和 DINO 初始化实验。项目入口：[Medical CIL Benchmark](https://github.com/xuliu9160-ops/medical-cil-benchmark)。运行时使用本目录提供的 `remcil` 版本。

数据集下载入口见[数据说明](../../docs/datasets.md)，初始化与模型权重见[权重说明](../../docs/weights.md)。

## 内容与版本

|目录（`templates/` 下）|用途|配置|
|---|---|---|
|`new_methods/`|实际运行的 AdaptFormer、L2P、MULTI_LANE、FT/MAS 匹配参照、公共预适配|`configs/{protocol}_s{seed}_{method}.json`|
|`p2l/`|**queue_revisions/20261010T022717Z/p2l_execution 的最终 P2L**|`configs/{protocol}_s{seed}_P2L_CA.json`|
|`validation/`|类别顺序与 DINO 初始化 MAS 实验|`configs/{order}_s{seed}_{T0或L值}.json`|
|`history/`|DINO 历史 T0、D-MAS、D-B/D-BS 辅助 readout 实际源码和配置|各目录 `configs/`；历史入口的资产限制见末节|
|`data_preparation/`|基础 manifest、划分、2D/3D 缓存生成源码及依赖库|辅助参考，不替代冻结划分重建|

每套运行代码自带 `remcil`、训练/评价/统计模块，不需要服务器上的历史代码目录。`config_index.json` 列出 135 份主配置及 encoder/T0 依赖。`notes/actual_sources.json` 只记录原来源位置；这些位置不是运行依赖。

P2L 来源于作者 `Songlin-Dong/MLCIL_P2L-CA` 提交 `eb848581b556bb900297ec87e772158293c8d6e3` 对齐后的执行版本；四协议 seed2027 的最终包记录为 24/24（其中 P2L 4/4）。见 `notes/completed_runs_snapshot.json`。后续 seed 的快照仅表示打包时状态，不要求训练结束。主线 `new_methods` 的历史方法库保留了旧分支以避免改变其他方法，但其构造器和运行入口均拒绝 P2L，且不提供旧 P2L 配置；**P2L 只能使用 `p2l/`**。

## 环境和路径

训练环境实测 Python 3.11、torch 2.11.0+cu128，其余版本见 `requirements.txt`。旧运行的画图使用独立系统 Python 的 matplotlib 3.5.2/scipy 1.10.1；便携版改用当前解释器，`requirements-plot.txt` 是兼容新 NumPy 的安装建议，未做全新环境验证。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt -r requirements-plot.txt
```

只使用已有 bound-pixel 缓存时，不需要 NIfTI 预处理依赖；从原始 CT 重新生成缓存才需要 `requirements-preprocess.txt`。第三方完整训练框架不在主运行的 import 链中，无需安装其各自庞大环境。

以下命令从本包根目录运行；把路径替换为本机位置。`--work` 必须是**尚不存在**的目录。模板中的 `${WORK}` 等由 configure 一次性替换；运行源码、输出、配置都在这个新目录，模板保留供 Git 管理。

```bash
export RUN=/absolute/path/midl_run
python tools/configure.py --work "$RUN" \
  --data /absolute/path/licensed_inputs \
  --cache /absolute/path/md-mcil-cache \
  --weights /absolute/path/weights \
  --mimic /absolute/path/mimic_cxr_jpg_2.1.0 \
  --ctrate /absolute/path/ctrate_media
```

缓存保留原目录后缀，包括 `releases/benchmark_v0.1.1` 及 manifest 引用的补充目录；不能只复制一个缓存子目录后随意扁平化。manifest 内原绝对 processed_path 由 `data.runtime_paths.prefix_map` 显式映射到新缓存根。主运行源码中的服务器专用路径已参数化；prefix_map 的旧路径键用于识别原 manifest，故有意保留。

## 划分、类别和监督

不随包提供患者标识、逐患者标签、预测、医学像素或缓存。**必要私有输入**是原发布版的 34 个冻结 manifest：

```
licensed_inputs/
  benchmark_v0.1.1/manifests/*.parquet
  benchmark_v0.2.0/manifests/*.parquet
```

完整文件名和 SHA256 在 `splits/input_requirements.json`。从自己有权访问的原发布版数据资产获取这些文件，不能拿新随机划分替代。本目录包含主运行需要的数据读取和处理代码；上述含医疗记录的输入须单独准备。

`frozen_recipes.json.gz` 包含 125 个输出的固定行顺序转换、类别置换和必要字段覆盖，**不含原 target 标签、患者 ID 或路径**。用输入校验和锁定行序，保留 exclusion_reason/QC/监督 mask。ordinary3 与 Shared5 来自 v0.1.1；ordinary4、exposure4 和三个顺序来自 v0.2.0。D 使用 ordinary4。重建规则生成时已逐表确认还原内容等于实际运行 manifest；只重新序列化 Parquet，不重新划分或修正原实验。

```bash
python tools/rebuild_splits.py --inputs /absolute/path/licensed_inputs --work "$RUN"
```

脚本拒绝输入 SHA 不符。Parquet 库版本可影响文件字节哈希，脚本记录是否与历史字节一致，并将输出实际哈希绑定到本地 protocol；科学字段保持原值。原实验已记录的 3 个 CT 异常（包含 train/dev 内容重叠）按原规则保留，不宣称数据独立性已重新通过。

|协议|总类别/累计 head 维数|监督与采样|
|---|---|---|
|ordinary4|18；6/10/14/18|introduced-only，CT 锚定、CXR deterministic cycle，来源损失各 0.5|
|ordinary3|18；6/12/18|同类采样规则，三阶段类别次序见 protocol.json|
|exposure4|18；6/10/14/18|原 ExposureLoader；损失按每步实际来源样本比例加权|
|Shared5（文件名 shared5）|5；2/4/5|Lung Opacity/Cardiomegaly → Atelectasis/Pleural Effusion → Consolidation；来源各 0.5|

四协议的完整类别顺序、阶段及 `supervised_classes_by_source` 在 `new_methods/protocols/*/protocol.json`。Shared5 映射在 `label_mapping.json`。基础标签规则在 `splits/*label_mapping.yaml`。三个额外顺序 O_PE_EARLY/O_RANDOM1/O_RANDOM2 的精确旧类别 ID→head 映射在 `validation/protocols/*/mapping.json`；冻结顺序常量在 `validation/scripts/common.py`，不再次随机生成。2D 只监督可用共享类别，未知/不可用标签由 mask 排除；读取和检查由各版 `remcil/data/labels.py`、`manifest_dataset.py` 及 provider 执行。

## 初始化及主要参数

DINO v1 ViT-B/16 原权重（343242485 bytes）：

```bash
mkdir -p /absolute/path/weights
curl -L --fail 'https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth' \
  -o /absolute/path/weights/dino_vitbase16_pretrain.pth
printf '%s  %s\n' bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e \
  /absolute/path/weights/dino_vitbase16_pretrain.pth | sha256sum -c -
```

URL 与校验值来自实际配置；本次未联网重新下载。`dino_init.py` 将 RGB patch 卷积折叠为灰度，并补偿输入归一化；映射 Transformer、CLS/位置嵌入，3D tokenizer 和分类 head 保持随机初始化。

初始化链：**DINO → 合法 T0 公共 encoder 预适配 → 丢弃旧 head/方法状态 → 方法自身 T0 → 增量阶段**。公共 encoder 包括两种 tokenizer 和共享 backbone。ordinary3/ordinary4 使用同 seed 的公共 encoder；原 seed2027 来自历史 D-MAS T0，2028/2029 来自 validation D T0。exposure4、Shared5 各自重新做协议匹配 preadapt。`dependencies.frozen.json` 和 `existing_encoders.json` 保留实际历史权重及 tensor SHA。

若没有历史大权重，可用本包 validation 的 D T0 重新生成（下节命令）。重新生成不承诺 checkpoint 字节或浮点结果与历史完全一致。`bind_encoder.py --regenerated` 明确记录这一点；若持有原权重，则省略该选项，强制检查历史 encoder tensor SHA。不会用普通 ImageNet 分类权重替换公共 encoder。

四新增方法及 FT/MAS：seed=2027/2028/2029；model/head/data-order 同 seed。ViT 768维、12层、12头、MLP ratio=4、LN eps=1e-6；2D 1×224×224、3D 1×112³，patch=16。AdamW lr=1e-4、betas=(.9,.999)、eps=1e-8；WD=.05，分类器 WD=0；每阶段10 epoch，10% warmup+cosine，最低lr比例=.1；batch CXR=32/CT=8，评价每来源8，FP32，无 AMP/DDP。四阶段更新数9050/6040/6040/6040；三阶段9050/9050/9050。准确数值以配置及 runtime.optimizer 为准。

- AdaptFormer：每层64维 adapter，scale/dropout=.1；跨阶段训练 adapter，仅训练新增 head。
- L2P：池10、每 prompt 长10、top4、batch voting、pull 系数1；初始化 Uniform(0,.01)。
- MULTI_LANE：20 selectors、前5层 prefix；每阶段新 path，旧 path 冻结，训练只走当前 path，评价拼接所有已学 path。
- P2L：第4–12层9个64维 CA，scale/dropout=.1；raw post-attention residual 输入，公式 `a + (MLP(LN2(a)) + CA(a))`；第6个block之后插入每类一个视觉prompt；T0训练CA，之后只训练新增prompt/head；ASL gamma+=(0)、gamma-=(4)、clip=.05。详见 `notes/p2l_paper_to_code.md`。
- FT/MAS：同一个 matched_T0 分叉，MAS λ=1，分叉后重新估计自己的 Omega。公共预适配不计作方法自身T0。ordinary3 的 AdaptFormer/L2P/matched_T0 复用同 seed ordinary4 的已验证 T0；MULTI_LANE 和最终P2L不做该复用。
- 顺序实验从 scratch 初始化，MAS λ=.25/.5/1；D 从 DINO 初始化，λ=.25/1。每个 order/seed 的增量分支共用自己的完整 T0 和 MAS 状态。

## 主运行命令

下面是便携入口命令模板，**本次没有执行训练、评价、GPU 检查或 bootstrap，也未验证全新环境端到端复现**。所有 GPU 命令由用户在目标机器显式启动。

先完成 configure 和 split 重建。生成 DINO 公共 encoder（如果使用原权重，可跳过训练，仅 bind）：

```bash
python tools/freeze.py --work "$RUN" --family validation
for seed in 2027 2028 2029; do
  CUDA_VISIBLE_DEVICES=0 python "$RUN/validation/scripts/worker.py" train "D_s${seed}_T0"
  python tools/bind_encoder.py --work "$RUN" --seed "$seed" \
    --checkpoint "$RUN/validation/outputs/D_s${seed}_T0/checkpoints/complete_T0.pt" --regenerated
done
python tools/freeze.py --work "$RUN" --family new_methods --family p2l
```

冻结后不要修改配置/源码/依赖。freeze 是本地新运行标识，不能冒充历史 freeze，也不能直接用于恢复已有运行的未完成 checkpoint。工具拒绝已有 checkpoint 的目录重新冻结。

以下循环给出四协议、六方法完整依赖顺序；ordinary4 必须在 ordinary3 前：

```bash
for seed in 2027 2028 2029; do
  for protocol in ordinary4 ordinary3 exposure4 shared5; do
    if [ "$protocol" = exposure4 ] || [ "$protocol" = shared5 ]; then
      CUDA_VISIBLE_DEVICES=0 python "$RUN/new_methods/scripts/runtime.py" train "${protocol}_s${seed}_preadapt"
    fi
    for method in matched_T0 AdaptFormer64_seqFT L2P MULTI_LANE FT_matched MAS_matched_lambda1; do
      CUDA_VISIBLE_DEVICES=0 python "$RUN/new_methods/scripts/runtime.py" train "${protocol}_s${seed}_${method}"
    done
    CUDA_VISIBLE_DEVICES=0 python "$RUN/p2l/scripts/runtime.py" train "${protocol}_s${seed}_P2L_CA"
    python "$RUN/new_methods/scripts/analysis.py" seal "${protocol}_s${seed}"
    python "$RUN/p2l/scripts/analysis.py" seal "${protocol}_s${seed}"
    for method in AdaptFormer64_seqFT L2P MULTI_LANE FT_matched MAS_matched_lambda1; do
      CUDA_VISIBLE_DEVICES=0 python "$RUN/new_methods/scripts/runtime.py" test "${protocol}_s${seed}_${method}"
    done
    CUDA_VISIBLE_DEVICES=0 python "$RUN/p2l/scripts/runtime.py" test "${protocol}_s${seed}_P2L_CA"
  done
done
```

评价读取每阶段保存 checkpoint，分别产生 silver+CT 与 expert+CT 结果。seal 要求对应参照的 dev 结果完整；不根据 test 选择 checkpoint。

顺序与 DINO 的完整增量分支（先完成对应 T0；D T0 上面已经生成，不会重复）：

```bash
for order in D O_PE_EARLY O_RANDOM1 O_RANDOM2; do
  for seed in 2027 2028 2029; do
    CUDA_VISIBLE_DEVICES=0 python "$RUN/validation/scripts/worker.py" train "${order}_s${seed}_T0"
    lambdas='L0p25 L0p5 L1p0'
    if [ "$order" = D ]; then lambdas='L0p25 L1p0'; fi
    for lam in $lambdas; do
      CUDA_VISIBLE_DEVICES=0 python "$RUN/validation/scripts/worker.py" train "${order}_s${seed}_${lam}"
    done
  done
  python "$RUN/validation/scripts/analyze.py" seal "$order"
  for seed in 2027 2028 2029; do
    for lam in $lambdas; do
      CUDA_VISIBLE_DEVICES=0 python "$RUN/validation/scripts/worker.py" test "${order}_s${seed}_${lam}"
    done
  done
done
```

便携版将历史 D_s2027_L1p0 的“复用旧 D-MAS 全轨迹”改为显式训练，并使 seed2027 从本地 D_s2027_T0 分叉；方法/超参数未改。历史复用记录在 `notes/validation_historical_reuse.json`。

## 主要统计

训练/评价之后，在本地私有结果目录运行；bootstrap 需要逐患者预测，这些预测不在代码包中：

```bash
for seed in 2027 2028 2029; do
  for protocol in ordinary4 ordinary3 exposure4 shared5; do
    python "$RUN/new_methods/scripts/analysis.py" bootstrap "${protocol}_s${seed}"
    python "$RUN/p2l/scripts/analysis.py" bootstrap "${protocol}_s${seed}"
  done
done
python "$RUN/p2l/scripts/summarize.py" --seeds 2027 2028 2029
for order in D O_PE_EARLY O_RANDOM1 O_RANDOM2; do
  python "$RUN/validation/scripts/analyze.py" bootstrap "$order"
done
python "$RUN/validation/scripts/analyze.py" rebuild
```

统计包括 disease-balanced mAP、AUROC、F/Fmean/Fws、类别/来源 retention、方法减 FT/MAS 的差值、三seed均值及样本SD（ddof=1）。配对患者簇 bootstrap 10000次，来源内患者重采样，不用患者区间替代训练seed不确定性。顺序/D 分支保留原 dev 选择及不同遗忘约束规则。

## 检查及必要缺项

```bash
CUDA_VISIBLE_DEVICES='' python tools/check.py --work "$RUN"
```

本次通过 Python语法、JSON解析、三个主入口的 CPU import、全部135份主配置及协议路径解析；并完成上述125份manifest重建规则的内存内容核对。未加载模型、读像素、读取/复制checkpoint或启动训练。最终检查结果在 `CHECKS.json`。迁移修改限于路径、独立入口、绘图解释器、重建/冻结工具及明确列出的历史复用变化；本机控制器绑定与首步调度记录仅在复制品中移除，原实验保持不变。

缺项为有意不打包的私有34份基准manifest、医学数据/缓存、DINO/公共encoder/各方法checkpoint、逐患者预测，以及 D-B/D-BS 的历史特征/head/inventory。必须自行提供对应授权数据或按上述主流程生成；只有原始影像而没有冻结manifest时，不能声称能恢复原论文划分。

`history/` 保留辅助 D-B/D-BS 的生成/拟合代码（`readout/scripts/extract.py`、`heads.py`；`source_bce/scripts/fit.py`）、原配置/冻结参数以及 `validation/scripts/readout_eval.py`。它们仍有历史私有inventory、feature-equivalence和冻结hash检查，属于**归档参考入口**，本次未将它们改造成全新环境一键重建，也不要直接运行恢复脚本 `t0_train_recovery.py`。若要重算这两个辅助结果，需先按其 `prepare.py`/freeze 输入说明补齐私有特征、标签索引、历史T0/head资产及对应校验记录。主33个顺序/D结果与四种新增方法不依赖这些辅助资产。基础 `data_preparation` 也供保留处理规则与合并使用；不要用其中划分生成器替代本包固定重建脚本。

九阶段实验另见 [nine_stage](../nine_stage/README.md)。本目录不含队列/控制器、训练日志、凭据、原始医疗数据、大权重或缓存。第三方来源与现有许可证保存在 `third_party/`；未为没有许可声明的本项目源码擅自添加新许可证。
