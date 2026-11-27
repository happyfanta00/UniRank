# 模型线上推理部署方案

本文档说明如何把 UniRank 训练好的模型部署成线上推理服务。这个方案有两个设计目标：

1. 部署链路中能拿到模型的**计算图**，并且可以直接修改它，方便做图层面的优化（例如算子融合、删除冗余计算）。
2. 部署链路中能拿到**提前编译好的 GPU 算子**（包括算子源码和编译后的二进制文件），方便单独替换或重写某个算子。

文中的示例以 `RankMixer_KuaiRand_Video_Action_Ablation_NumLayers_Large` 这个实验训练出的模型为例。其他模型的做法相同，只需要按各自的 `forward` 函数补充稠密部分的写法（见第四节第 2 步）。

---

## 一、整体思路

部署分成两个阶段：离线导出和线上推理。

**离线导出阶段**（每次训练出新模型后执行一次）：

```
训练得到的权重文件 (.model)
        │
        ▼
构建模型，加载权重，切换到推理模式
        │
        ▼
把模型拆成两部分：
  ├── 稀疏部分：embedding 表（按特征 id 查向量）
  └── 稠密部分：注意力、RankMixer 层、多任务输出塔
        │
        ├──► 导出 embedding 表 ─────────────────►  embedding 表文件（线上加载到 GPU 显存）
        │
        ▼
用 torch.export 导出稠密部分 ──────────►  计算图文件（可读、可修改）
        │
        ▼
用 AOTInductor 提前编译计算图 ─────────►  编译产物包（GPU 算子二进制 + 算子源码 + 调用这些算子的 C++ 代码 + 稠密部分权重）
```

**线上推理阶段**（服务进程中每个请求都会执行）：

```
请求中的特征 id（在 CPU 内存中）
      │
      ▼
拷贝到 GPU
      │
      ▼
查 embedding 表，得到特征向量（稀疏部分，在计算图之外，用 libtorch 的查表操作完成）
      │
      ▼
把特征向量送进编译好的稠密部分（AOTInductor 编译产物，由 C++ 加载执行）
      │
      ▼
各个任务的预测概率（点击、关注、点赞、评论、转发、长播），拷贝回 CPU 内存
```

用到的两个 PyTorch 官方工具：

- **`torch.export`**：把 PyTorch 模型的执行过程完整记录成一张计算图（`ExportedProgram`）。这张图可以保存成文件、打印成可读的文本，也可以用代码遍历和改写。
- **AOTInductor**：PyTorch 的提前编译器（AOT 即 Ahead-Of-Time，意思是"在部署前就编译好"）。它把计算图编译成一个 `.pt2` 包，包里有：用 Triton 生成并编译好的 GPU 算子（`.cubin` 文件）、负责按顺序调用这些算子的 C++ 代码，以及由这些代码编译出的动态库（`.so` 文件）。线上服务可以用 C++ 直接加载这个包，不需要 Python 环境。

---

## 二、为什么要把稀疏部分和稠密部分分开

以示例模型为例，参数规模如下：

| 部分 | 参数量 | 大小（单精度浮点） | 内容 |
|---|---|---|---|
| 稀疏部分（embedding 表） | 约 5.13 亿 | 约 2 GB | 37 个特征各一张表，主要是 `item_id` 的表：3200 万个视频，每个 16 维 |
| 稠密部分 | 约 684 万 | 约 27 MB | 目标注意力、tokenizer、6 层 RankMixer、6 个任务输出塔 |

把两部分分开有以下好处：

1. **计算图更干净**：稠密部分的计算图只包含真正需要优化的计算（矩阵乘法、层归一化、激活函数等）。如果把 embedding 也放进去，图里会多出几十个查表操作，以及为每个输入特征生成的形状检查操作，干扰分析和优化。
2. **编译产物更小**：只编译稠密部分时，编译产物包约 28 MB；如果把 embedding 一起编译，2 GB 的 embedding 表会被直接写进 `.so` 动态库，产物包超过 2 GB。
3. **权重更新更灵活**：推荐模型的 embedding 表通常更新频繁，而且体积大。分开以后，embedding 表可以独立更新、独立存储（放在 GPU 显存、CPU 内存或专门的 embedding 服务中都可以）。更新 embedding 表时不需要重新编译稠密部分，而稠密部分只有约 27 MB，重新编译一次也只需要十几秒。
4. **两部分都可以单独优化**：查 embedding 表本身也是一个值得单独优化的环节（例如把多个特征的查表合并成一个算子、加热点缓存），和稠密计算的优化互不影响。

---

## 三、代码位置和运行步骤

### 代码文件

| 文件 | 作用 |
|---|---|
| `serving/model_utils.py` | 加载训练好的模型；把特征分成用户特征和视频特征；稀疏部分的查表函数；稠密部分的模块定义 |
| `serving/export_model.py` | 离线导出：检查拆分后的模型和原模型输出一致，导出计算图，用 AOTInductor 编译，导出 embedding 表 |
| `serving/cpp/ranking_model.h`、`ranking_model.cpp` | C++ 线上推理：加载 embedding 表和编译产物，完成"查表 + 稠密部分"的完整推理 |
| `serving/cpp/benchmark.cpp` | C++ 线上推理的性能测试程序 |
| `serving/cpp/build.sh` | 编译 C++ 代码 |
| `serving/dump_test_samples.py` | 从测试集读取真实样本，保存成线上请求的格式，供性能测试使用 |
| `serving/benchmark_python.py` | 对照组性能测试（原始模型、Python 加载编译产物），以及 C++ 预测结果的准确性核对 |
| `serving/setup_cuda_home.sh` | 在没有安装 CUDA 工具包的机器上，用 NVIDIA 的 pip 包拼出编译所需的 CUDA 目录 |

所有产物写到 `serving_artifacts/<实验 id>/` 目录（已加入 `.gitignore`）：

| 产物 | 内容 |
|---|---|
| `dense_exported_program.pt2` | 稠密部分的计算图（包含权重），可以用 `torch.export.load` 重新读取 |
| `dense_graph.txt` | 计算图的可读文本 |
| `dense_graph_core_aten.txt` | 分解到 PyTorch 核心算子集合（Core ATen）后的计算图文本 |
| `dense_aoti.pt2` | AOTInductor 编译产物包 |
| `embedding_tables.pt` | 稀疏部分的 37 张 embedding 表和特征顺序，C++ 可以直接读取 |
| `serving_manifest.json` | 本次导出的说明：特征顺序、输入输出形状、PyTorch 版本、编译时使用的 GPU |
| `test_samples.pt` | 从测试集读取的真实样本（性能测试使用） |
| `benchmark_cpp.json`、`benchmark_python.json` | 性能测试结果 |

### 运行步骤

以下命令都在仓库根目录执行，使用第 0 号 GPU。

```bash
EXPID=RankMixer_KuaiRand_Video_Action_Ablation_NumLayers_Large
ARTIFACTS=serving_artifacts/$EXPID
export CUDA_VISIBLE_DEVICES=0

# 0. 准备 CUDA 编译环境。已经安装 CUDA 12.8 工具包的机器，直接设置 CUDA_HOME 即可，跳过这一步
bash serving/setup_cuda_home.sh
source serving_artifacts/cuda_home/env.sh

# 1. 离线导出：计算图、编译产物、embedding 表
python -m serving.export_model --expid $EXPID

# 2. 从测试集读取真实样本（性能测试使用）
python -m serving.dump_test_samples --expid $EXPID --num_samples 65536

# 3. 编译 C++ 线上推理和性能测试程序
bash serving/cpp/build.sh

# 4. C++ 线上推理性能测试，同时输出所有样本的预测结果
./serving/cpp/build/benchmark --artifacts $ARTIFACTS \
    --predictions_out $ARTIFACTS/cpp_predictions.f32 \
    --results_out $ARTIFACTS/benchmark_cpp.json

# 5. 对照组性能测试，并核对 C++ 预测结果的准确性
python -m serving.benchmark_python --expid $EXPID --cpp_predictions $ARTIFACTS/cpp_predictions.f32
```

C++ 测试程序还支持 `--repeats N`（每个批大小测 N 轮，吞吐取各轮的中位数），以及用 `--package`、`--tables`、`--samples` 分别指定编译产物、embedding 表和样本文件。

第 1 步的输出中会打印两项检查：拆分后的模型和原模型的最大差异（应为 0），以及编译产物和原模型的最大差异（示例模型约 2e-7）。

---

## 四、离线导出（`serving/export_model.py`）

### 第 1 步：构建模型并加载训练好的权重

实现在 `serving/model_utils.py` 的 `load_trained_model`。需要注意两点：

- 构建模型时要关闭训练时用的 `torch.compile`（`enable_torch_compile=False`），否则模型的子模块会被替换成编译后的包装对象，影响导出。
- 训练时保存的权重文件中，参数名带有 `torch.compile` 加上的 `_orig_mod.` 前缀，加载前需要去掉。

```python
state_dict = torch.load(checkpoint_path, map_location="cpu")
state_dict = {name.replace("._orig_mod", "").replace("_orig_mod.", ""): value
              for name, value in state_dict.items()}
model.load_state_dict(state_dict, strict=True)
model.eval().to("cuda:0")
```

### 第 2 步：拆分稀疏部分和稠密部分

**特征的分组和顺序。** 模型的输入特征分成两组（`split_feature_names`）：

- 用户特征（31 个）：用户 id、用户画像、上下文（时段、星期等），每条样本一个 id。
- 视频特征（6 个）：`item_id`、`video_type`、`primary_tag`、`music_type`、`duration_bucket`、`action`，每条样本有 101 个位置的 id（100 个历史视频，最后 1 个是目标视频）。

两组内部的特征顺序都和 `feature_map.json` 中的顺序一致，这也是原模型拼接 embedding 向量时使用的顺序。

**线上请求的输入格式**（也是 C++ 推理接口的输入）：

| 输入 | 类型和形状 | 内容 |
|---|---|---|
| `user_ids` | int64 `[批大小, 31]` | 每列是一个用户特征的 id |
| `item_ids` | int64 `[批大小, 101, 6]` | 每个位置 6 个视频特征的 id；前 100 个位置是历史视频，最后 1 个是目标视频 |
| `mask` | float32 `[批大小, 100]` | 历史序列中有效位置为 1，填充位置为 0 |

**稀疏部分**（`sparse_lookup`）：每个特征在自己的 embedding 表中查出 16 维向量，再按特征顺序拼接：

```python
user_context_emb = torch.cat(
    [nn.functional.embedding(user_ids[:, i], table) for i, table in enumerate(user_tables)], dim=-1)
    # [批大小, 31 × 16 = 496]
item_seq_emb = torch.cat(
    [nn.functional.embedding(item_ids[:, :, i], table) for i, table in enumerate(item_tables)], dim=-1)
    # [批大小, 101, 6 × 16 = 96]
```

C++ 线上推理（`RankingModel::SparseLookup`）执行的是完全相同的步骤。

**稠密部分**（`RankMixerDenseTower`）是一个新的 `nn.Module`，它**只引用原模型中的稠密子模块**，不引用 embedding 层。这一点很重要：如果新模块直接持有整个原模型，导出时会把没有用到的 2 GB embedding 参数一起保存进计算图文件。它的 `forward` 和 `model_zoo/RankMixer.py` 中 `RankMixer.forward` 的后半段完全对应，只是把输入从"特征 id"换成了"查表之后的特征向量"：

```python
class RankMixerDenseTower(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.attention_layers = model.attention_layers
        self.unified_tokenizer_layer = model.unified_tokenizer_layer
        self.unified_interaction_layers = model.unified_interaction_layers
        self.tower = model.tower
        self.output_activation = model.output_activation
        self.tokenizer_uses_field_input = model.tokenizer_uses_field_input
        self.num_tokenizer_fields = model.num_tokenizer_fields
        self.embedding_dim = model.embedding_dim
        self.num_tasks = model.num_tasks

    def forward(self, user_context_emb, item_seq_emb, mask):
        batch_size = mask.shape[0]
        target_emb = item_seq_emb[:, -1, :]
        sequence_emb = item_seq_emb[:, :-1, :]
        seq_pooling_emb = self.attention_layers(target_emb, sequence_emb, mask)
        feature_embeddings = torch.cat([user_context_emb, target_emb, seq_pooling_emb], dim=-1)
        if self.tokenizer_uses_field_input:
            feature_embeddings = feature_embeddings.reshape(
                batch_size, self.num_tokenizer_fields, self.embedding_dim)
        tokens = self.unified_interaction_layers(self.unified_tokenizer_layer(feature_embeddings))
        pooled = tokens.mean(dim=1)
        predictions = [self.output_activation[i](self.tower[i](pooled))
                       for i in range(self.num_tasks)]
        return torch.cat(predictions, dim=1)   # [批大小, 6]，6 个任务的预测概率
```

其他模型要使用这套部署流程，需要按同样的方式写一个稠密部分的模块，并登记到 `serving/model_utils.py` 的 `DENSE_TOWERS` 中。

导出脚本会先检查：稀疏部分加稠密部分的输出，和原模型直接推理的输出完全一致（示例模型误差为 0），检查不通过就停止导出。

### 第 3 步：导出计算图

批大小设置为动态维度，同一份导出结果可以处理 1 到 16384 之间任意大小的请求批次（上限可以用 `--max_batch_size` 调整）。导出用的样例输入批大小为 64：如果样例批大小为 1，`torch.export` 会把批大小当成固定值 1。

```python
batch = Dim("batch", min=1, max=16384)
exported_program = export(dense_tower, (user_context_emb, item_seq_emb, mask),
                          dynamic_shapes=({0: batch}, {0: batch}, {0: batch}))
torch.export.save(exported_program, "dense_exported_program.pt2")
core_aten_program = exported_program.run_decompositions()   # 分解到核心算子集合
```

这一步得到的就是**计算图**。示例模型分解到核心算子后共 420 个节点，主要是矩阵乘法、维度变换、层归一化和逐元素运算。

### 第 4 步：提前编译计算图

使用默认编译选项。稠密部分的权重会直接打包进编译产物，线上加载后就能推理，不需要另外加载权重。

```python
package_path = torch._inductor.aoti_compile_and_package(exported_program, package_path="dense_aoti.pt2")
```

示例模型编译耗时约 15 到 20 秒，编译产物约 28 MB。

### 第 5 步：导出 embedding 表

37 张 embedding 表按特征顺序保存到 `embedding_tables.pt`，连同两组特征的名称列表。这个文件用 `torch.save` 保存，C++ 端用 `torch::pickle_load` 读取。

### 编译产物中有什么

`.pt2` 文件是一个 zip 压缩包，解压后的主要内容：

| 文件 | 内容 | 用途 |
|---|---|---|
| `data/aotinductor/model/*.wrapper.cpp` | 按顺序调用所有算子的 C++ 代码。**每个 Triton 算子的 Python 源码以注释形式保存在这个文件里** | 查看执行顺序、查看和修改算子源码 |
| `data/aotinductor/model/*.cubin` | 每个 Triton 算子编译后的 GPU 二进制，一个算子对应一个文件 | 线上直接加载执行 |
| `data/aotinductor/model/*.wrapper.so` | 由上面的 C++ 代码编译出的动态库，稠密部分的权重也打包在里面 | 线上直接加载执行 |
| `*_metadata.json` | 编译时的元信息 | 排查问题 |

示例模型的编译产物中，算子分为两类：

1. **Triton 融合算子（共 14 个）**：由编译器自动把多个小运算合并成一个 GPU 算子，例如 `triton_per_fused_add_native_layer_norm_8`（加法和层归一化融合）、`triton_poi_fused_add_gelu_7`（加法和 GELU 激活融合）。这些算子的源码和二进制都在包里，可以直接修改。
2. **调用现成库的算子**：22 次普通矩阵乘法、12 次批量矩阵乘法、4 次带偏置的矩阵乘法（都调用 cuBLAS），以及 1 次注意力计算（调用 PyTorch 自带的高效注意力实现）。这部分的源码不在包里，但调用位置和参数在 `wrapper.cpp` 中可以看到。

---

## 五、线上推理（`serving/cpp/ranking_model.cpp`）

### C++ 推理接口

`RankingModel` 封装了完整的线上推理，服务进程不依赖 Python：

```cpp
#include "ranking_model.h"

c10::InferenceMode inference_mode_guard;   // 推理模式：不记录梯度

// 服务启动时创建一次：读取 embedding 表放到 GPU 显存，加载稠密部分的编译产物
unirank_serving::RankingModel model("dense_aoti.pt2", "embedding_tables.pt", torch::Device(torch::kCUDA, 0));

// 每个请求：输入已经拷贝到 GPU 上（形状见第四节第 2 步的输入格式）
torch::Tensor predictions = model.Predict(user_ids, item_ids, mask);   // float32 [批大小, 6]
```

`Predict` 内部分两步，两步也可以单独调用（性能测试就是这样分阶段计时的）：

1. `SparseLookup`：对 37 个特征逐个用 `torch::embedding` 查表，再拼接成两个向量张量。
2. `DenseForward`：把两个向量张量和 `mask` 交给 AOTInductor 编译产物的加载器（`torch::inductor::AOTIModelPackageLoader`）执行。

示例模型的服务启动（读取 2 GB embedding 表并加载编译产物）耗时约 9 秒。

C++ 代码用 `bash serving/cpp/build.sh` 编译，它会链接当前 Python 环境中 PyTorch 自带的 C++ 库（libtorch），需要设置好 `CUDA_HOME`。

### 用 Python 加载编译产物（用于调试和验证）

```python
runner = torch._inductor.aoti_load_package("dense_aoti.pt2")
user_context_emb, item_seq_emb = sparse_lookup(user_tables, item_tables, user_ids, item_ids)
predictions = runner(user_context_emb, item_seq_emb, mask)
```

### 模型更新

稠密部分的权重打包在编译产物里，所以每次训练出新模型后，重新执行离线导出（第三节第 1 步），得到新的编译产物包和 embedding 表文件。用新文件替换旧文件，再重启服务或者重新创建 `RankingModel`，就完成了更新。

本方案不支持服务运行中不重启就替换权重（热更新）。如果以后需要，可以在编译时把权重放在编译产物外面，再通过加载器的 `load_constants` 接口替换权重，届时需要单独验证。

### embedding 表的部署

示例模型的 embedding 表约 2 GB，整体放在推理 GPU 的显存中。如果以后 embedding 表增大到单张 GPU 放不下，可以改成放在 CPU 内存或者专门的 embedding 服务中，只把查到的向量传给 GPU，稠密部分的编译产物不需要任何改动。

---

## 六、线上推理性能测试

### 测试方法

**测试样本**：测试集（2022-05-06 至 2022-05-08，共 3302 万条样本）中的 65536 条真实样本，由 `serving/dump_test_samples.py` 读取。读取时使用的是 `run_expid.py` 做测试评估时的同一个数据加载器（`RankDataLoader`，测试阶段，不打乱顺序），所以特征 id、历史序列和 `mask` 和模型测试时看到的完全一样。数据加载器用 4 个工作进程并行读取，这些样本来自测试集前 4 个数据块各自开头的 16384 条。这些样本的历史序列都是满的 100 条；各任务的正样本比例为：点击 38.7%、关注 0.05%、点赞 2.5%、评论 0.16%、转发 0.03%、长播 27.5%。

**每次请求的完整流程**（和线上一致）：

1. 请求的特征 id 和 `mask` 在 CPU 的锁页内存中（模拟请求已经解析完成）；
2. 拷贝到 GPU；
3. 稀疏部分：查 embedding 表；
4. 稠密部分：执行编译产物；
5. 把预测结果拷贝回 CPU 内存，请求结束。

**请求的取法**：把 65536 条样本按批大小切成连续的若干段，第 k 次请求使用第 (k 除以段数的余数) 段。批大小较小时，每次请求用的都是不同的样本；批大小为 4096 时只有 16 段，会循环使用。

**计时方法**：

- 每个批大小先预热 50 次，再正式测量 500 次。
- **端到端延迟**：从开始拷贝输入到预测结果回到 CPU 内存的 CPU 墙钟时间，统计平均值和第 50、90、99 百分位数。
- **各阶段耗时**：在各阶段之间插入 CUDA 事件，测量 GPU 时间线上每个阶段占用的时间，取平均值。小批量时 GPU 经常在等待 CPU 发起下一个算子，这部分等待时间也计入所在阶段。
- **吞吐**：批大小除以端到端平均延迟，即每秒处理的样本数。测试中同一时刻只有一个请求在执行，没有测试多个请求并发的情况。

**对照组**（`serving/benchmark_python.py`，同样的样本、同样的流程和计时方法）：

- **原始模型逐算子执行**：训练代码中的原始模型，在 Python 中由 PyTorch 逐个算子执行，不做任何编译。
- **Python 加载编译产物**：和 C++ 线上推理执行相同的查表和编译产物，只是由 Python 调用。

**准确性核对**：三种方式分别对全部 65536 条样本做预测，以原始模型的预测为基准，计算其他两种方式的最大差异，并分别计算每个任务的 AUC 和 logloss。

**测试环境**：单张 NVIDIA RTX PRO 6000 Blackwell Server Edition（测试时机器上其他 GPU 空闲），PyTorch 2.8.0（CUDA 12.8），全程单精度浮点，矩阵乘法不使用 TF32（PyTorch 默认设置）。

### 测试结果

**C++ 线上推理**（单位：毫秒；吞吐单位：样本/秒）

| 批大小 | 平均延迟 | p50 | p90 | p99 | 拷贝到 GPU | 稀疏部分 | 稠密部分 | 拷贝回 CPU | 吞吐 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.784 | 0.781 | 0.803 | 0.822 | 0.019 | 0.285 | 0.455 | 0.018 | 1,275 |
| 16 | 0.698 | 0.693 | 0.721 | 0.755 | 0.018 | 0.381 | 0.275 | 0.016 | 22,924 |
| 64 | 0.853 | 0.850 | 0.870 | 0.894 | 0.023 | 0.340 | 0.468 | 0.014 | 75,045 |
| 256 | 0.959 | 0.957 | 0.971 | 0.985 | 0.039 | 0.323 | 0.574 | 0.015 | 267,054 |
| 1024 | 1.734 | 1.732 | 1.745 | 1.759 | 0.114 | 0.271 | 1.322 | 0.018 | 590,623 |
| 4096 | 4.963 | 4.962 | 4.970 | 4.975 | 0.420 | 0.565 | 3.943 | 0.026 | 825,380 |

同样的测试重复运行 3 次，各批大小的平均延迟相差不超过 4%（批大小 4096 的三次结果为 4.84 到 4.96 毫秒）。

**三种方式的端到端平均延迟对比**（单位：毫秒）

| 批大小 | 原始模型逐算子执行 | Python 加载编译产物 | C++ 线上推理 | C++ 相对原始模型的加速 |
|---:|---:|---:|---:|---:|
| 1 | 2.605 | 1.008 | 0.784 | 3.3 倍 |
| 16 | 2.740 | 0.997 | 0.698 | 3.9 倍 |
| 64 | 2.901 | 1.069 | 0.853 | 3.4 倍 |
| 256 | 2.898 | 1.158 | 0.959 | 3.0 倍 |
| 1024 | 2.877 | 1.922 | 1.734 | 1.7 倍 |
| 4096 | 5.641 | 4.823 | 4.963 | 1.1 倍 |

**准确性**（65536 条真实测试样本）

三种方式的预测与原始模型的最大差异：Python 加载编译产物和 C++ 线上推理都是 7.2e-7。每个任务的 AUC 和 logloss 在三种方式下完全相同（保留 6 位小数）：

| 任务 | AUC | logloss |
|---|---:|---:|
| 点击 is_click | 0.796994 | 0.531114 |
| 关注 is_follow | 0.768338 | 0.004239 |
| 点赞 is_like | 0.949227 | 0.059911 |
| 评论 is_comment | 0.858388 | 0.010271 |
| 转发 is_forward | 0.819008 | 0.002373 |
| 长播 long_view | 0.810610 | 0.459403 |

这些指标只在 65536 条样本上计算，用于核对三种方式是否一致，不能代替完整测试集上的评估结果。关注和转发的正样本只有几十条，这两项 AUC 的波动会比较大。

### 结果分析

1. **批大小 256 及以下时，延迟主要花在 CPU 发起 GPU 算子上，而不是 GPU 计算。** 批大小从 1 增加到 256，端到端延迟只从 0.78 毫秒增加到 0.96 毫秒。用 PyTorch profiler 测量，批大小为 1 时稠密部分在 GPU 上的实际计算时间约 0.17 毫秒，但这一阶段在 GPU 时间线上占了 0.45 毫秒，其余时间都在等 CPU 发起下一个算子。
2. **批大小为 1 时，稠密部分比批大小 16 还慢**（0.455 毫秒对 0.275 毫秒）。原因是批大小为 1 时，cuBLAS 把矩阵乘法换成了另一套实现（矩阵乘向量、点积加归约），每次推理的 GPU 算子数从 79 个增加到 92 个。这个规模下耗时由算子的发起开销决定，算子变多，延迟就变长。
3. **批大小 256 及以下时，稀疏部分占端到端延迟的 34% 到 55%**（0.29 到 0.38 毫秒）。一次查表包括 37 次 embedding 查找和 2 次拼接，每一步都是一个单独的 GPU 算子，同样受发起开销限制。
4. **批大小为 4096 时，稠密部分占端到端延迟的 80%**（3.94 毫秒），这时 GPU 计算本身是主要耗时，矩阵乘法是主要的优化对象。
5. **拷贝输入到 GPU 在大批量时开始明显**：批大小为 4096 时 0.42 毫秒，占 8.5%。主要是 `item_ids`：4096 × 101 × 6 个 int64，约 20 MB。
6. **C++ 和 Python 调用同一个编译产物**：批大小 1024 及以下时 C++ 快 0.19 到 0.30 毫秒，差距来自 Python 解释器的调用开销；批大小为 4096 时两者的差距在重复测试的波动范围内。

---

## 七、在这条链路上做优化的位置

**计算图层面**

- 直接修改 `ExportedProgram`：它的计算图是一张 FX 图，可以用 Python 遍历节点、替换或删除节点，改完后再交给第四节第 4 步编译。
- 在编译器内部插入自定义的图变换：通过 `torch._inductor.config.post_grad_custom_post_pass` 注册一个函数，编译器会在完成自身的图优化之后调用它。

**算子层面**

- 用 `torch.library.triton_op` 注册自己写的 Triton 算子，并在模型代码中调用。这样注册的算子对编译器可见，会被一起编译进 `.pt2` 包，线上用 C++ 加载时同样可以使用。
- 打开编译选项 `max_autotune`，让编译器为矩阵乘法等算子尝试多种实现，并选出最快的一种。
- 以 `wrapper.cpp` 中保存的 Triton 算子源码为起点，找出耗时最高的算子，针对性地重写。
- 半精度（bfloat16）推理：训练时就是用 bfloat16 做的混合精度训练，可以减少大批量时矩阵乘法的耗时。

**减少算子发起开销**（针对性能测试结果分析中的第 1 到 3 点，对小批量请求最有效）

- 用 CUDA Graphs 把一次推理的所有 GPU 算子录制下来，之后每个请求一次性提交，省去逐个发起算子的开销。录制的图和输入形状绑定，需要为几个常用批大小分别录制，请求按批大小补齐后使用。
- 把 37 个特征的查表合并成一个算子：例如把同一组特征的表拼成一张大表，每个特征的 id 加上各自的行偏移，一次查完。

**稀疏部分的其他优化**

- 特征 id 改用 int32 传输，拷贝到 GPU 的数据量减半。
- 为高频视频的 embedding 做缓存（embedding 表放不进 GPU 显存时需要）。

以上优化都还没有实现和测试。

---

## 八、环境要求

- PyTorch 2.8 或更高版本（本方案在 PyTorch 2.8.0、CUDA 12.8 下验证）。
- 离线导出和编译 C++ 代码时，需要 C++ 编译器（g++）和 **CUDA 工具包的头文件与库**。AOTInductor 需要把生成的 C++ 代码链接成 `.so` 动态库，它通过 `CUDA_HOME` 环境变量找到 CUDA 工具包。
  - 推荐做法：安装和 PyTorch 版本匹配的 CUDA 12.8 工具包，并设置 `CUDA_HOME`。
  - 无法安装 CUDA 工具包时，执行 `bash serving/setup_cuda_home.sh`。它会用 pip 安装 `nvidia-cuda-nvcc-cu12` 和 `nvidia-cuda-cccl-cu12`，把这两个包和 PyTorch 自带的 `nvidia-*` 包中的头文件和库汇总到 `serving_artifacts/cuda_home`，再执行 `source serving_artifacts/cuda_home/env.sh` 设置环境变量。
- 线上推理机器上只需要 PyTorch 的 C++ 库（libtorch）、CUDA 运行库和 GPU 驱动，不需要 Python，也不需要 CUDA 编译器。
- 编译产物和 GPU 架构绑定：在哪种 GPU 上编译，就只能在同一种架构的 GPU 上运行（编译时使用的 GPU 记录在 `serving_manifest.json` 中）。如果线上 GPU 型号和编译机器不同，需要在线上同型号的 GPU 上重新编译。
