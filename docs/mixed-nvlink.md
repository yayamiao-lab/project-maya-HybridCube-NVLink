# Project Maya · 混合立方体 NVLink 实测与复现

[English overview](../README.md) · [中文首页](../README.zh-CN.md) · [上游 v1.2.48](https://github.com/mw00/project-maya/tree/580ba5b5aeb9c1d21c952ab5e4ce896f2374d0a8) · [完整历史数据与分析 CLI](https://github.com/yayamiao-lab/V100-Inference-Lab)

**Build from this checkout.** The default branch includes four correctness changes, an AVX2 specialization, two optional CUDA paths and a narrowly scoped index repair tool. Check FITQ metadata before loading. The model tests used four Tesla V100 SXM2 32 GB cards. The service timings are specific to these runs. The changes below have separate upstream submissions.

## 从源码开始

使用 Linux、GCC 13.3、CUDA Toolkit 12.9、Ninja 和 CMake。引擎按 SM 70 编译。保留 [GGML 的上游固定版本](../third_party/ggml/VERSION.txt)。已准备该版本的 llama.cpp 时，可在配置阶段传 `-DMAYA_GGML_DIR=/path/to/llama.cpp`。不要把另一个版本的现成引擎当作这份代码的测试对象。

```sh
git clone https://github.com/yayamiao-lab/project-maya-HybridCube-NVLink.git
cd project-maya-HybridCube-NVLink
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON
cmake --build build -j 8 --target maya-ds4 ds4_fitq_test ds4_fitq_gpu_test \
  ds4_topk_policy_test ds4_slot_check_test
DS4_FITQ_TEST_NO_BENCH=1 ./build/ds4_fitq_test
./build/ds4_topk_policy_test
./build/ds4_slot_check_test
python3 -B -m unittest tools.test_repair_fitq_1214
```

用一张空闲 V100 完成合成算子测试。独立单行测试需要 80 个 SM 的 SM 70 设备。无需权重。

```sh
nvcc -std=c++17 -O2 -arch=sm_70 -Iinclude tests/ds4_fitq_single_row.cu -o build/single_row
for fused in 0 1; do
  for row in 0 1; do
    DS4_FITQ_FUSED_DOWN=$fused MAYA_DS4_FITQ_SINGLE_ROW=$row ./build/ds4_fitq_gpu_test
  done
  DS4_FITQ_FUSED_DOWN=$fused MAYA_DS4_FITQ_SINGLE_ROW=1 ./build/single_row
done
```

## FITQ 1214

### 先核实索引和旋转

[受影响的模型修订](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4/tree/ab1dc6d72510440c5a2df2ff29d4b3fe9e11b91e)中，融合 gate/up 记录只有一个输出旋转宽度。这个修订的路由 gate 需要 64，up 需要 128。CPU 已能按角色读宽度，CUDA 也要分别执行逆旋转。引擎只使用索引给出的信息，加载成功无法证明宽度正确。

仅当标准 FITQ 包已准备好、外置表路径和分词器已正确配置时使用以下工具。路径替换为本机值。输出须为原包之外的新目录。读取期间不要替换原文件。

```sh
PACK=/path/to/original-pack
FIXED=/path/to/new-pack
python3 tools/ds4/repair_fitq_1214.py "$PACK" "$FIXED"
./build/maya-ds4 --pack "$FIXED" --pack-info
```

[修复脚本](../tools/ds4/repair_fitq_1214.py)校验原始 LF 索引、完整权重和预计输出索引的 SHA-256，修改 40 × 384 条路由 W3 记录，保留 W1、共享专家、down、偏移和权重。新目录仍引用原权重和外置表，需保留原文件。它不检查外置表的数值内容。其他模型、已修复索引或摘要不匹配时应停止，不能强制套用。回退时切回原目录和配套的引擎。

本次在完整 266.94 GB 权重上运行，脚本耗时约 292 秒。新索引与先前实测过的修正版逐字节一致，合并版 `--pack-info` 读出 40 层、每层 384 个路由专家和每 token 六选。三个合成文件测试覆盖索引、权重不匹配、拒绝覆盖和重复修复。

### 本次合并版整模检查

双路 EPYC 7B12、4 × V100 SXM2 32 GB、Ubuntu 24.04，物理设备顺序 0、3、1、2。两组双链路在逻辑编号上相邻，其他卡对为单链路。使用同一份合并版可执行文件和上面的修正版索引。每次新建服务，固定 64 个 CPU 线程、1,024 MiB 预留、温度 0、禁用思考。每个配置第一轮为三条 192 token 生成、一道新读检索、12 道基础题和一次工具调用，热轮重跑三条生成和检索，共 21 次。速度按三条生成的总 token 数除以引擎总解码秒数。检索另取 1,533 个新输入 token 除以预填秒数。

| 配置 | 就绪 s | 首轮生成 tok/s | 热轮生成 tok/s | 热轮检索 tok/s | 基础题 | 请求完成 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TP4 · 单行开启 | 137.62 | 19.48 | 25.39 | 304.86 | 10/12 | 21/21 |
| 两组 TP2 · 提前归还 | 130.43 | 21.69 | 26.61 | 116.92 | 9/12 | 21/21 |

- TP4 使用 `--max-context 8192 --dspark none --vision off` 和 `MAYA_DS4_FITQ_SINGLE_ROW=1`，保留默认后缀设置。8,193 个专家位于 GPU，7,167 个在 CPU 侧。两次检索和工具调用正确。基础题错在 Python 和日期题。
- 两组 TP2 使用 `--max-context 32768 --dspark on --vision on`，单行优化关闭，开启 `DS4_EARLY_BORROW_RESTORE=1` 和 `DS4_CHECK_LEND=1`。两次新读检索与工具调用均正确。前后两轮各检查 480 个借出槽位分片，差异都为零。基础题错在小数、Python 和日期题。
- 这些设置同时改变分组、上下文和草稿等变量，不能用两行速度相除来衡量某一个补丁的收益。请求完成只表示协议与生成流程正常，判题另计。

## 短序列的索引优化

DSA 的压缩键全部会被保留时，索引选择可以直接写出顺序下标。该路径保留压缩 KV 与索引键的更新，只跳过专用于打分和全选的工作。设 `MAYA_DS4_INDEX_ALL=1`，同时使用 `--dspark off --suffix-draft 0`，保持图关闭。只对 CUDA 单会话普通单步、键数在 1 到 512 之间、键与候选块均全选且计划完全一致的行生效。真正排名、投机、旁流、图或探针路径沿用原实现。取消变量后重启即可回退。

以下为本次单独的[索引补丁](https://github.com/mw00/project-maya/pull/2451)整模结果。使用同一份二进制，Maya-S TP4、容量 32,768、原生 FP8 Engram、`DS4_AR_P2P=1`、`DS4_AR_AG_MAX=40960`。三次独立启动，按表格顺序。每次在首轮后用中文、代码、英文各两条 192 token 热请求，再分开统计两次新读检索。

| 顺序 | 开关 | 就绪 s | 首轮生成 tok/s | 热轮生成 tok/s | 热轮检索 tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| A | 关闭 | 88.94 | 22.85 | 36.27 | 815.86 |
| B | 开启 | 86.84 | 27.17 | 40.90 | 836.72 |
| A 再测 | 关闭 | 87.97 | 27.08 | 40.11 | 834.94 |

每轮 12 个请求均正常完成，三次检索都通过。相对首次 A，B 和第二次 A 的六条短请求输入分别全部相同，回答分别全部不同。B 比第二次 A 快约 2%，首次和末次对照自身也有明显变化。没有固定生成轨迹或证明逐位相同的 logits。默认关闭。

### 复算本次速度

以下是上述独立索引补丁和 FITQ 合并版的本轮计时摘要。就绪时间从启动记录落盘到健康检查完成。每条短生成固定 192 个输出，每项检索新读 1,533 个输入。数组顺序为中文、代码、英文，在 S 热轮中重复两遍。单位均为毫秒。总速度按总 token 除以对应的总秒数，不对逐请求的速度做算术平均。

```python
# name -> (first decode, warm decode, warm recall prefill)
timings = {
    "s0": ([10561.4, 6616.5, 8026], [5651.7, 5238, 5618.9, 5515.5, 4658.3, 5077.4], [1883.4, 1874.6]),
    "s1": ([8610.5, 5755, 6831.4], [5142.2, 4899.2, 4805.6, 4571.3, 4236.9, 4508.3], [1830.4, 1833.9]),
    "s2": ([8731.8, 5983, 6553.6], [5044.9, 4694.3, 5004.7, 4923.2, 4489.5, 4565.2], [1848.1, 1824]),
    "f4": ([12051, 8766.7, 8756], [7359.6, 7781.7, 7545.3], [5028.5]),
    "f2": ([10926.1, 6887.5, 8746.8], [8029.3, 6161.9, 7456.7], [13112]),
}
for name, (first, warm, recall) in timings.items():
    print(name, *(round(1000 * count * len(ms) / sum(ms), 2)
                  for count, ms in [(192, first), (192, warm), (1533, recall)]))
```

s0、s1、s2 分别是索引关闭、开启、再关闭。f4 是单组 TP4，f2 是两组 TP2。重复输入用于功能与时延检查，不构成独立题库。

## 补丁与验证

| 变更 | 证据与适用边界 |
| --- | --- |
| [并行加载所有权 #2442](https://github.com/mw00/project-maya/pull/2442) | 仅给描述符移交加锁。四线程 2,048 个描述符，原版五次缺失 93 到 259 个，修复后五次均为零。ThreadSanitizer 基线报告竞争，修复轮未报。[独立复现程序](https://github.com/yayamiao-lab/V100-Inference-Lab/blob/main/tools/check_owners.py) |
| [提前归还槽位 #2443](https://github.com/mw00/project-maya/pull/2443) | 非首组的 FITQ 专家由格式专用路径查找 NUMA 或打包源。其他格式仍检查普通主存指针。必要时可用 `DS4_EARLY_BORROW_RESTORE=0` 回退。 |
| [共享专家 TP 校验 #2449](https://github.com/mw00/project-maya/pull/2449) | FITQ 索引优先，缺项再查普通张量。按角色核对全部六个维度。不要把通过形状校验当作数值正确的证明。 |
| [输出旋转 #2448](https://github.com/mw00/project-maya/pull/2448) | 脉冲输入，五对不同输出宽度，单行及 7、17、33 行。原版 GPU 核每种融合设置有 290 项失败，修复后全部通过。 |
| [AVX2 解码 #2446](https://github.com/mw00/project-maya/pull/2446) | 支持的四个编码在 1 到 16 个 token 间复用解码块。单线程 t3 合成专家，1 token 从 22.19–22.48 降至 3.93–3.97 ms，4 token 从 88.65–88.68 降至 6.33 ms。独立三方比较的 2,050,048 个整数相同。 |
| [Volta 单行 #2450](https://github.com/mw00/project-maya/pull/2450) | `MAYA_DS4_FITQ_SINGLE_ROW=1`，SM 70、80 SM、宽度 5,120、分片 512 或 640、六选且编码匹配。默认关闭。两种融合设置各八组配对通过，CUPTI 确认 gate/up 与 down 都启动了原版和专用核。 |
| [全选索引 #2451](https://github.com/mw00/project-maya/pull/2451) | 逐一测试 1 到 512 个键，另测零键、513、需要筛选和计划不符等回退条件。 |

合并版本通过 FITQ CPU、Top-K 策略、槽位、全套 FITQ GPU 四种开关组合和两种单行回归。HIP 映射与 Intel 源码转换检查通过，未在这两种硬件或 Apple 设备上运行。Qwen4 文档清单在原版和修改版均报告 `maya.py` 第 17810、17812 行的两条 `_latest_family_config` 分支未登记。该检查仍未通过。

## 早期调优经验

1. **先查能否答对。** Maya 1.2.45 系列对照取 39 个下一词位置，原生 MXFP4 TP2 为参考。只放行载入的 FITQ TP4 平均 KL 为 4.8294，仅改 CUDA 为 4.9459，仅改索引为 1.7375，两项配套为 0.0533。这个小样本用于定位首次偏离。
2. **测首包、解码和尾部。** 在前一批 Maya-S 的 1,533 新 token 检索上，原版 GPU 直连比主存中转预填提高 52.6% 到 57.4%。试验性的 128 线程块有一次中断，未随本 fork 启用。
3. **算子结果只回答算子问题。** 早期单行专家算子延迟降低约两成，六次独立进程正反序复测的热轮生成配对增幅为 3.88%。[六次原数](https://github.com/yayamiao-lab/V100-Inference-Lab/blob/main/data/hybrid.csv)
4. **先找最后到达的卡。** Maya-S 关闭投机后，短组 573 个普通步中，单步归约核平均 5.433 ms，DSA 打分 0.341 ms。按四卡均值定义慢归约，占次数 8.10% 的归约贡献约 55% 核时。等待、复制与核时可以重叠。[分段与口径](https://github.com/yayamiao-lab/V100-Inference-Lab/blob/main/docs/measurements.md)

## 上游讨论

[描述符竞争 #2440](https://github.com/mw00/project-maya/issues/2440) · [长提示中断 #2441](https://github.com/mw00/project-maya/issues/2441) · [共享专家 #2444](https://github.com/mw00/project-maya/issues/2444) · [四卡归约 #2445](https://github.com/mw00/project-maya/issues/2445) · [输出旋转 #2447](https://github.com/mw00/project-maya/issues/2447)

模型和上游代码各自的许可条款仍然适用。本仓不提供权重，也不包含实验时使用的 GSQ 专用适配二进制。
