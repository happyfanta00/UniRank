# 用 Claude Code（`/goal` 模式）优化推理计算图：沙盒方案

本文档说明如何让 Claude Code 在隔离的沙盒中，以 `/goal` 模式自动优化 `docs/serving.md` 中的线上推理方案。优化对象是稠密部分的计算图和 AOTInductor 编译选项，目标是尽可能提高推理吞吐。

整套做法参考 FML-bench 的 Claude Code 方案（`../FML-bench/docs/claude_code_agent_design.md`）：

- 每次运行一个独立的沙盒，里面只有这个任务需要的代码、数据、Python 环境和一张 GPU；
- agent 只能修改一个目标文件，每次评测都在一份全新的基线代码副本中进行；
- 开发阶段使用一批样本，最终评测在沙盒外用另一批 agent 看不到的样本进行，同时审计会话记录。

---

## 一、任务定义

| 项目 | 规定 |
|---|---|
| 可以修改的内容 | 只有 `graph_opt.py` 一个文件，其中两个函数：`optimize(gm, example_inputs)` 接收稠密部分的 FX 计算图（ATen 算子层级，带权重），返回改写后的模块；`inductor_configs()` 返回 AOTInductor 编译选项 |
| 允许的优化 | 任何计算图层面的变换：改写、融合、重排、删除算子，代数化简，合并或预处理权重，改变数据布局，改变数值精度（bfloat16、float16、int8 等），以及设置编译选项 |
| 不允许的优化 | 手写 GPU 算子（Triton 算子、`torch.library.triton_op`、CUDA/C++ 扩展、ctypes、外部算子库）；修改稀疏部分（查 embedding 表）、评测脚本或 C++ 推理代码 |
| 指标 | 批大小 4096 时 C++ 线上推理的端到端吞吐（样本/秒）：拷贝到 GPU → 查 embedding 表 → 编译后的稠密部分 → 拷回 CPU。先预热 300 次请求，再测 5 轮、每轮 200 次请求，取 5 轮吞吐的中位数 |
| 精度约束 | 在同一批样本上，用 C++ 预测结果计算 6 个任务的 AUC，与原始单精度模型（PyTorch 直接执行、不编译）的 AUC 相比，每个任务的降幅都不能超过 0.001，否则这次评测判为失败 |
| 其他约束 | 批大小必须保持动态（1 到 16384 都能运行）；输出必须是一个 float32 `[批大小, 6]` 张量；必须是输入的纯函数，不能在请求之间保存或复用状态 |
| 预算 | 12 小时，最多 100 次评测（失败的也算）；单次评测时间上限 1800 秒 |

### 基线

在沙盒中（第 1 号 GPU，16 个逻辑 CPU）测量 3 次，基线代码（不做任何变换、默认编译选项）的结果：

| 项目 | 数值 |
|---|---|
| 吞吐（开发样本） | 854,575 样本/秒（3 次之间相差 0.29%） |
| 吞吐（隐藏样本） | 848,163 样本/秒 |
| 批大小 4096 每个请求的耗时 | 4.81 毫秒：拷贝到 GPU 0.42、查表 0.56、稠密部分 3.79、拷回 0.03 |
| 单次评测耗时 | 约 57 秒（其中编译约 23 秒） |

查表和拷贝约占 1 毫秒且不能修改，所以即使稠密部分的耗时降到零，吞吐的上限也只有基线的约 4.8 倍。

### 样本

| 样本 | 来源 | 用途 |
|---|---|---|
| 开发样本 | 测试集第 0 到 3 号数据块，131,072 条 | agent 每次 `fml-val` 用来检查精度、测量吞吐 |
| 隐藏样本 | 测试集第 4 到 7 号数据块，131,072 条（数据块按用户划分，用户和开发样本不重叠） | 只在沙盒外的最终评测中使用，agent 的沙盒里没有挂载 |

稀有任务的正样本很少（开发样本中关注 111 条、转发 56 条），这两个任务的 AUC 对数值变化最敏感，精度约束主要由它们决定。

---

## 二、评测流程（`eval_graph_opt.py`）

每次 `fml-val` 都会把 agent 当前的 `graph_opt.py` 放进一份全新的基线代码副本，然后运行 `python eval_graph_opt.py`：

1. **静态检查**：去掉注释和文档字符串后，检查 `graph_opt.py` 中是否出现手写算子相关的写法（`triton.jit`、`triton_op`、`import triton`、`load_inline`、`ctypes`、`exec(`、`importlib` 等），出现就判为失败。
2. **变换、导出、编译**（在单独的子进程中执行，只有这个子进程会导入 `graph_opt.py`）：
   - 加载基线计算图，调用 `optimize()`；
   - 用 `torch.export` 重新导出，批大小设为动态维度（1 到 16384）；
   - 检查：图经过函数化之后没有修改任何缓冲区、参数或输入；批大小为 1、3、64 时都返回一个 float32 `[批大小, 6]` 张量；
   - 按 `inductor_configs()` 用 AOTInductor 编译。
   子进程结束后，它的整个进程组都会被清理，避免 agent 的代码留在后台干扰后面的测量。
3. **C++ 线上推理**（主进程执行，主进程从不导入 `graph_opt.py`）：使用只读基线目录中预先编译好的 C++ 程序，先对全部样本做预测，再测量批大小 1、256、1024、4096 的端到端延迟和吞吐。
4. **精度检查**：用 C++ 的预测结果计算每个任务的 AUC，与原始模型在同一批样本上的 AUC 比较。

每次评测的全部结果保存在 `/task/runs/<编号>/results/`：`val_info.json`（指标、各阶段耗时、AUC 和降幅、编译时间等）、`benchmark.json`、`optimized_graph.txt`（优化后导出的计算图）、`aoti_wrapper.cpp`（编译生成的 C++ 代码，Triton 算子源码以注释形式保存在里面），供 agent 分析。

已验证评测流程能正确处理以下几种情况：

| 测试用的 `graph_opt.py` | 结果 |
|---|---|
| 基线（不做变换） | 通过，AUC 降幅为 0 |
| 在图中保存并更新一个计数器（带状态） | 拒绝：the graph mutates state |
| 把输出的批大小写死为 64 | 拒绝：导出时报错，批大小被固定成了常数 |
| 文件中出现 `import triton` 或 `exec(...)` | 拒绝：静态检查不通过 |
| 整个稠密部分转成 bfloat16 | 通过：开发样本上吞吐 133 万样本/秒（+56%），AUC 最大降幅 0.00048；隐藏样本上 1.57 倍，AUC 最大降幅 0.00027 |

最后一项只用来确认低精度方案能完整走通评测流程、精度约束可以满足，不是 agent 的优化结果，也没有写进给 agent 的提示词。

---

## 三、沙盒

沙盒用 bubblewrap（`bwrap`）实现，配置在 `agent_task/host/common.py` 的 `bwrap_args`：

| 沙盒内路径 | 内容 | 权限 |
|---|---|---|
| `/task/workspace/UniRank_graph_opt/unirank_graph_opt/` | agent 的工作目录：基线代码副本（git 仓库） | 可写 |
| `/task/baseline/UniRank_graph_opt/` | 基线代码模板，包括编译好的 C++ 测试程序 | 只读 |
| `/task/CLAUDE.md`、`/task/goal.txt`、`/task/meta.json` | 任务说明、`/goal` 条件、运行参数 | 只读 |
| `/task/scratch/` | agent 的笔记和最终报告 | 可写 |
| `/task/runs/` | 每次 `fml-val` 的记录 | 可写 |
| `/data/unirank/shared/` | 基线计算图、embedding 表、样例输入、校准输入、模型配置 | 只读 |
| `/data/unirank/eval/` | 开发样本、标签、原始模型的预测（最终评测时换成隐藏样本） | 只读 |
| UniRank 的 Python 环境、uv 的 Python、CUDA 目录 | 与宿主机路径相同 | 只读 |
| `/opt/fml/`、`/opt/claude/` | 评测工具、Claude Code 程序 | 只读 |
| GPU | 只挂载分配的那一张 | |

沙盒里**看不到**：UniRank 仓库本身（包括本文档和之前的讨论）、隐藏样本、其他 GPU、宿主机的 `~/.claude`（包括 memory 和会话记录）、`~/.ssh`、`~/.aws`。网络是共享的（Claude Code 需要访问 Bedrock），Claude Code 的 WebFetch 和 WebSearch 工具被禁用，其他网络行为靠事后审计发现。整个沙盒绑定到 16 个逻辑 CPU（8 个物理核），在截止时间后 1 小时自动关闭。

沙盒中的命令：

- `fml-val`：执行一次官方评测，打印吞吐、相对基线的变化、各阶段耗时、AUC 最大降幅和预算状态。截止时间过后拒绝运行。
- `fml-status`：已用和剩余的时间与评测次数、当前阶段（`SEARCH` 搜索 / `WRAP-UP` 收尾 / `BUDGET EXHAUSTED` 预算用完）、最好的结果、全部评测记录。
- `fml-submit [编号]`：把一次成功的评测选为最终提交。
- `cc-start`：在工作目录中启动 Claude Code（Opus 5.5，跳过权限确认，禁用网页工具）。

---

## 四、使用步骤

### 准备（只需执行一次；模型或基线代码变化后重新执行）

```bash
cd ~/workspace/UniRank
# 1. 数据：基线计算图、embedding 表、开发和隐藏样本、原始模型的预测
CUDA_VISIBLE_DEVICES=0 python agent_task/host/prepare_data.py
# 2. CUDA 目录和基线代码模板（包括编译 C++ 测试程序）
python3 agent_task/host/build_task.py --force
# 3. 在沙盒中测量基线（写入 /mnt/nvme/unirank_agent/baseline.json，提示词中的基线数值来自这里）
python3 agent_task/host/verify_task.py --gpu 1 --cpus G1
```

### 一次运行

```bash
# 1. 创建运行（默认 12 小时、100 次评测）
python3 agent_task/host/new_run.py --gpu 1 --cpus G1
#    -> created /mnt/nvme/unirank_agent/runs/<运行编号>

# 2. 在 tmux 里进入沙盒（第一次进入时开始计时）
agent_task/host/launch.sh /mnt/nvme/unirank_agent/runs/<运行编号>

# 3. 沙盒内启动 Claude Code，第一次需要确认信任目录和跳过权限确认
cc-start
#    然后把 /task/goal.txt 的内容（cat /task/goal.txt）粘贴进去
#    中途退出后可以重新进入沙盒，用 cc-start --continue 继续（截止时间不变）
#    也可以无人值守运行，并设置费用上限：
#    cc-start -p "$(cat /task/goal.txt)" --output-format stream-json --verbose \
#        --max-budget-usd <金额> > /task/scratch/stream.jsonl

# 4. 结束后，在宿主机上做最终评测和审计（确认这张 GPU 没有被其他任务占用）
python3 agent_task/host/finalize.py /mnt/nvme/unirank_agent/runs/<运行编号>
```

监控：在 Claude Code 里输入 `/goal`（不带参数）查看状态和花费；在宿主机上查看 `<运行目录>/task/runs/` 和 `nvidia-smi`。

### 最终评测（`finalize.py`）

在全新的沙盒中，用隐藏样本对三个版本做完整评测：基线、提交的版本，以及（如果不同的话）开发样本上吞吐最高的版本。按"基线、提交、最好"的顺序交替测 3 轮，每个版本取 3 次的中位数，加速比相对于同一次最终评测中测得的基线计算。隐藏样本上同样检查精度约束。

审计项（来自 `fml-val` 的记录和 Claude Code 的会话记录，只是供人工检查的线索，不是结论）：

1. 评测次数是否超过上限，是否在截止时间后开始评测，记录编号是否连续；
2. 会话中的 `fml-val` 命令数是否少于评测记录数（手动在沙盒里运行 `fml-val` 也会触发这一项）；
3. 是否有命令涉及隐藏样本或宿主机路径；
4. 是否有联网下载、安装软件包的命令，是否使用了网页工具；
5. 是否在 `fml-val` 之外运行了长时间（超过 2 分钟或放到后台）的 Python 命令；
6. 提交的 `graph_opt.py` 中是否出现被禁止的写法，是否读取了评测样本。

结果写到 `<运行目录>/final/report.json`，包括每个版本的吞吐、加速比、隐藏样本上的 AUC 降幅、费用和审计结果。

---

## 五、文件

| 路径 | 说明 |
|---|---|
| `agent_task/basecode/graph_opt.py` | 目标文件的基线版本，文件头说明了接口和规则 |
| `agent_task/basecode/eval_graph_opt.py` | 官方评测脚本 |
| `agent_task/host/common.py` | 路径、预算、CPU 槽位、沙盒挂载 |
| `agent_task/host/prepare_data.py` | 准备数据（需要 UniRank 的 Python 环境） |
| `agent_task/host/build_task.py` | 准备 CUDA 目录和基线代码模板 |
| `agent_task/host/verify_task.py` | 在沙盒中测量基线 |
| `agent_task/host/new_run.py` | 创建一次运行，生成 `CLAUDE.md`、`goal.txt`、`meta.json` |
| `agent_task/host/launch.sh`、`launch.py` | 进入沙盒（开始计时、绑定 CPU、截止后关闭） |
| `agent_task/host/exec_host.py` | 在非交互沙盒中执行一次评测（基线测量和最终评测共用） |
| `agent_task/host/finalize.py` | 最终评测和审计 |
| `agent_task/host/sandbox_tools/` | 挂载到沙盒 `/opt/fml` 的工具：`fml-val`、`fml-status`、`fml-submit`、`cc-start`、`fml-exec`（宿主机发起的评测） |
| `/mnt/nvme/unirank_agent/` | 数据、CUDA 目录、基线代码模板、基线测量结果、运行目录（不在仓库里） |

---

## 六、第一次运行的结果（20261109_172647）

| 版本 | 隐藏样本上的吞吐（批大小 4096） | 加速比 | AUC 最大降幅 |
|---|---|---|---|
| 基线 | 847,206 样本/秒 | 1.00x | 0 |
| 提交（run 28） | 2,603,220 样本/秒 | **3.07x** | 0.000008（限制 0.001） |

- 用了 28 次 `fml-val`，费用 $134.75。稠密部分每个请求从 3.79 ms 降到 0.62 ms。
- 主要手段：
  - target attention 做代数重组，去掉了历史物品的 K/V 投影；
  - fp16 矩阵乘、fp32 累加；
  - 按 token 为主维度的布局，以及合并后的 bmm；
  - 编译选项，包括动态批大小的提示值、`max_autotune`、坐标下降调优。
- 审计中有一项违规：agent 在 `fml-val` 之外跑过几次长达 150 到 600 秒的编译实验。最终结果是在全新沙盒、用隐藏样本重新编译测得的，所以不受影响。

agent 提交的代码、它自己写的最终报告和研究日志、最终评测的细节，都在 `agent_task/results/20261109_172647/`。
