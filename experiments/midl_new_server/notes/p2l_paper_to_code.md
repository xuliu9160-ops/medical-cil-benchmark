# P2L-CA：论文—作者代码—本项目裁决

固定提交 `eb848581b556bb900297ec87e772158293c8d6e3`，日期 `2026-07-31T05:16:38Z`。此前检索未定位，本次找到。源码许可证 Apache-2.0，逐文件SHA与获取UTC见 sources/download_manifest.json。

唯一公式：`a=x+Attention(LN1(x)); y=a+(MLP(LN2(a))+CA(a))`。CA只返回缩放支路，接 raw a。正文的MLP规范化细节与Fig3连线歧义由两条作者block实现裁决。

|项目|冻结裁决|证据类别|来源/实现|
|---|---|---|---|
|CA输入/残差|a=x+Attention(LN1(x)); y=a+(MLP(LN2(a))+CA(a)); CA内部不再加residual|作者代码|author/models/ca_model/vit_adapter_21k.py:163-186; author/models/ca_p2l/clip/model_adapter.py:224-241 → code/new_methods.py:p2l_block|
|CA分支缩放|0.1|作者代码|author/models/ca_model/ca_model.py:24-31 → code/new_methods.py:AuthorAlignedCA|
|CA分支dropout|ReLU后dropout=0.1，上投影前|作者代码|author/models/ca_model/vit_adapter_21k.py:151-157,77-89 → code/new_methods.py:AuthorAlignedCA|
|CA额外LayerNorm|none|作者代码|author/models/ca_model/ca_model.py:26 → code/new_methods.py:AuthorAlignedCA|
|CA down初始化|Kaiming Uniform(a=sqrt(5))|作者代码|author/models/ca_model/vit_adapter_21k.py:61-67 → code/new_methods.py:AuthorAlignedCA|
|CA up及bias|up weight=0；down/up bias=0|作者代码|author/models/ca_model/vit_adapter_21k.py:61-67 → code/new_methods.py:AuthorAlignedCA|
|CA范围/宽度|一基4–12，零基3–11，9×64瓶颈|论文定义＋作者调用|sources/p2l.html III-D/IV-A; author/README.md num_adapter_layers=9; author/models/ca_model/vit_adapter_21k.py:151 → code/new_methods.py:PreparedMethod.__init__|
|视觉prompt|每个已学类一个768维视觉prompt；绝非4个/类|论文定义|sources/p2l.html III-C → code/new_methods.py:PreparedMethod.start_stage/forward|
|插入层与次序|第6个block执行完后，进入零基6之前 [all_seen_prompts,CLS,patches]|论文定义|sources/p2l.html III-C equation → code/new_methods.py:PreparedMethod.forward|
|独立疾病head|每类prompt输出接相应独立w_i,b_i；无跨类head混合|论文定义|sources/p2l.html III-C FFN classifiers → code/new_methods.py:ClassHeads.forward|
|随机视觉prompt初始化|保持Normal(0,.02)，方法独立CPU RNG；作者无语言可运行配置未给细节|文献缺省/披露惯例|R/W原型已披露；不冒认作者确认 → code/new_methods.py:PreparedMethod.start_stage|
|head初始化|保持torch Linear(d,1)默认初始化、按类隔离RNG|文献缺省/披露惯例|R/W原型已披露；不冒认作者确认 → code/new_methods.py:ClassHeads.expand|
|旧参数冻结|T0 CA/current prompts/heads；T1+仅新prompt/head，旧参数不进AdamW|论文定义＋公共benchmark覆盖|sources/p2l.html III-C/D; author/engine.py later-stage WD=0仅作来源 → code/new_methods.py:PreparedMethod.start_stage/parameter_groups|
|ASL|保持原冻结ASL，合法元素mean、非法target先sanitize|论文定义＋原冻结公开适配|sources/p2l.html III-E; mainline_snapshot/public_recipe.json → code/new_methods.py:asl_elements/source_loss|
|无语言作者配置|固定commit缺README引用配置；use_text_feature=False分支没有随机视觉prompt基线|作者代码|author/README.md; sources/tree.json; author/models/ca_model/ca_model.py:104-127 → code/new_methods.py:PreparedMethod|
|README prompt_length=4|文本context token数，非每类视觉prompt数|作者代码|author/models/ca_model/clip/prompt_learner.py:76-120 → code/new_methods.py:PreparedMethod|
|公共训练配方|保持lr1e-4, betas(.9,.999),eps1e-8,WD .05/head0；WarmupCosine；第10epoch末|公共benchmark覆盖|mainline_snapshot/public_recipe.json; configs/*.json → scripts/runtime.py:optimizer/train_step|
|来源与监督|普通/Shared5 .5/.5；exposure原ExposureLoader+实际当步样本比例；eval每来源8|公共benchmark覆盖|mainline_snapshot/protocol_qualification.json; mainline_snapshot/analysis_plan.json → scripts/runtime.py:loader/train_step/eval_stage|
|共同encoder|只复用合格共同encoder，丢旧head及方法状态；P2L真实自身T0|公共benchmark覆盖|evidence/encoder_qualification.json → scripts/runtime.py:create_model/enc_asset|

随机视觉prompt与head初始化是已披露惯例；不将文本context length混入视觉prompt数量。原型仅在隔离副本中修正，不修改旧freeze/SPEC_GAP历史。
作者纯Adapter/Attention/Block仅提取类定义作CPU参考，未导入作者环境、下载模型或运行训练入口。
已有主线test曾公开；本次是有版本记录的技术补齐，不声称整个比较从未看过test。本次未读取任何逐例预测或dev/test指标来裁决实现。