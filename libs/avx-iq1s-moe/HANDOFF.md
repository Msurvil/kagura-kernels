# IQ1_S MoE 验证与交接

## v2 本会话验收

2026-12-28 在当前 Linux x86-64、4 vCPU Ryzen 7 5800X 虚拟机上完成 v2 架构优化。此环境没有暴露 AVX-VNNI，因此压测运行在 AVX2+FMA 路径。VNNI 源文件仍通过 GCC VEX intrinsic 探测和编译，运行期会按 CPUID 选择路径。

### v2 变更

- `src/avx2.cpp` 与 `src/vnni.cpp` 新增最多五个 token 的点积微内核。每个输出行只解码一次 IQ1_S 权重，同时在寄存器中累加活跃 token。`src/moe.cpp` 对 gate、up 和 down 都使用该接口。
- `MoeWorkspace` 预分配每专家活跃 token 索引和合并后的 route weight。重复专家 ID 只计算一次，权重抵消为零的 token 不进入热路径。
- gate/up 和 down 分成 64 行的专家 × 输出行 tile，通过持久线程池动态分发。阶段之间只有预分配 scratch 的依赖，没有锁和热路径堆分配。
- `tests/test_main.cpp` 增加五 token SIMD 微内核断言，以及 M=1..5、重复/不同专家、空路由、抵消权重和 1/2/4/8 线程一致性测试。

### v2 本机结果

构建与测试均使用 `-j2`。新增代码通过以下检查。

```sh
cmake -S . -B build-v2 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-v2 -j2
ctest --test-dir build-v2 --output-on-failure -V

cmake -S . -B build-avx2-v2 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DIQ1S_ENABLE_AVXVNNI=OFF
cmake --build build-avx2-v2 -j2
ctest --test-dir build-avx2-v2 --output-on-failure -V

cmake -S . -B build-v2-sanitize -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-Og -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -fno-pie' \
  -DCMAKE_EXE_LINKER_FLAGS=-no-pie
cmake --build build-v2-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-v2-sanitize --output-on-failure -V

cmake -S . -B build-v2-tsan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-O1 -fsanitize=thread -fno-omit-frame-pointer -fno-pie' \
  -DCMAKE_EXE_LINKER_FLAGS=-no-pie
cmake --build build-v2-tsan -j2
TSAN_OPTIONS=halt_on_error=1 setarch "$(uname -m)" -R \
  ctest --test-dir build-v2-tsan --output-on-failure -V
```

Release、AVX2-only、ASan/UBSan 和 TSan 均为 `1/1`。单测最低逐 token 余弦为 `0.999999999993`，压测最低逐 token 余弦为 `0.999999999998`。本机会话的 `simd_path` 为 `AVX2+FMA`。

基线和 v2 使用同一压测命令，基线从提交 `2f593fb` 的干净归档构建。下表是 `cold-4` 的完整前向平均耗时，单位为毫秒。

| M | 线程 | `2f593fb` | v2 | 加速比 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 30.096 | 31.079 | 0.97× |
| 1 | 2 | 18.724 | 17.620 | 1.06× |
| 1 | 4 | 9.388 | 9.449 | 0.99× |
| 4 | 1 | 120.141 | 39.439 | 3.05× |
| 4 | 2 | 74.442 | 22.459 | 3.31× |
| 4 | 4 | 38.441 | 12.444 | 3.09× |
| 5 | 1 | 154.157 | 47.335 | 3.26× |
| 5 | 2 | 94.174 | 26.985 | 3.49× |
| 5 | 4 | 48.978 | 14.882 | 3.29× |

M=4 在 1/2/4 线程的总耗时加权平均加速为 `3.13×`，M=5 为 `3.33×`。M=1 没有权重复用机会，结果处于计时噪声范围。v2 仍按旧定义输出逻辑 `GB_per_s`，该字段把每个 token 的专家字节数计入分子，不能当作实际 DRAM 流量。

## 当前状态

2026-12-28，在 Linux x86-64、4 vCPU 的 Ryzen 7 5800X 虚拟机上完成。CMake 3.28.3，Ninja 1.11.1。运行路径为 AVX2+FMA。虚拟机未暴露 AVX-VNNI，内存代际未核实。本文的实测性能仅适用于该环境。

| 阶段 | 本地提交 | 内容 |
| --- | --- | --- |
| 验证基线 | `6a9f2f04004f5ea3d418e9907449fd13f150859a` | 在线激活量化、运行期分发、持久化线程池、参数与精度校验、修正缓存测量 |
| 优化后的代码 | `acc54c171fab54407dbf62c530de2228a7e332c5` | 共享子块解码、AVX2 整组扩展、VNNI 精确整数权重、穷举网格点积测试 |
| 历史文档 | `2f593fb` | API、基准格式和原生 AVX-VNNI 验收步骤。CSV 输出可由基准命令重新生成。 |
| v2 架构优化 | `fb41a06` | 五 token 点积微内核、专家 × 行 tile 调度、活跃路由表和完整回归/压测 |

v2 提交后 `git status --short` 无输出。收尾检查使用 `git status --short`、`git log -3 --oneline` 和 `git diff --check`。构建目录与临时工具均可由下述命令重新生成或由系统工具替代。

### 文件清单

- 构建和分发涉及 `CMakeLists.txt`、`src/cpu.cpp`、`src/simd_internal.hpp`。公开的 CPU 查询声明集中在 `include/iq1s_moe/moe.hpp`，移除了工作区内重复的私有 `src/cpu.hpp`。
- 激活、权重及点积涉及 `include/iq1s_moe/activations.hpp`、`src/activations.cpp`、`src/iq1s.cpp`、`src/grid_simd.hpp`、`src/avx2.cpp` 和 `src/vnni.cpp`。
- 路由、工作区和线程池涉及 `include/iq1s_moe/moe.hpp`、`src/moe.cpp`、`src/thread_pool.hpp` 和 `src/thread_pool.cpp`。
- 测试及基准涉及 `tests/test_main.cpp`、`bench/bench_moe.cpp`、[优化前 CSV](bench/results/avx2-before.csv) 和 [优化后 CSV](bench/results/avx2-after.csv)。使用说明见 [README.md](README.md)。

## 公共 API

| 接口 | 调用约定 |
| --- | --- |
| `IQ1SBlock`、`quantize_iq1s`、`dequantize_iq1s_block`、`dequantize_iq1s` | 每块 256 个权重、50 字节。合成量化器用于可重复的测试和基准。 |
| `MoeModel(H, I, experts)`、`expert(i)` | H、I 为正且可被 256 整除。每个专家包含 `gate[I,H]`、`up[I,H]`、`down[H,I]`。通过 `QuantizedMatrix::row_blocks` 填入 IQ1_S 块，或用 `quantize` 读取行优先 FP32。SIMD 工作区容纳 32 个专家。 |
| `Route` | 每个 token 一条，`count` 为 0–8。要求专家索引有效且权重有限。重复专家合并权重，空路由输出零。 |
| `MoeWorkspace(max_tokens, H, I, threads)` | 预分配中间结果、分专家缓冲和线程池。线程数含调用线程，0 自动选择，范围 1–32。只读模型可共享，每个并发调用独占一个工作区。同步的 `parallel_for` 不可重入。 |
| `gated_mlp_forward`、`gated_mlp_forward_bf16` | 参数顺序为模型、输入、M、路由、输出、工作区。输入分别为 FP32 或 BF16 位模式，输出为 FP32。输入与输出均为独立的行优先 `[M,H]` 缓冲，`1 ≤ M ≤ max_tokens`。已测 M=1–5。非法参数返回 `false`。 |
| `reference_moe_forward`、`explicit_moe_forward`、`dequantize_matrix` | 分别为逐项标量参考、先解压再计算的参考和整矩阵解码。后两者分配内存，适合小规模交叉检查。 |
| `quantize_activations`、`quantize_activations_bf16` | 每行列数为 256 的倍数，输出容量至少为 `rows * columns / 256`。每块记录 int8 值、`max_abs / 127` 和整数和。SIMD 开关使用 `cpu_has_avx2_fma()` 或传 `false`。 |
| `cpu_has_avx2_fma()`、`cpu_has_avx_vnni()`、`selected_simd_path()` | 前两者检查硬件和 OS 向量寄存器支持。后者还检查构建时是否编入内核，优先级为 AVX-VNNI、AVX2+FMA、标量。 |

## 验证结果

各配置均运行全部 CTest 用例，编译并行度固定为 `-j2`。原始工作区、基线和优化后均通过 GCC Release、Debug ASan/UBSan 及 TSan。下表为优化后的单次结果。

| 配置 | 结果 | 时间 | 单测最低逐 token 余弦 |
| --- | --- | ---: | ---: |
| GCC 13.3 Release | 1/1 | 3.27 s | 0.999999999993 |
| GCC 13.3 Debug + ASan/UBSan | 1/1 | 21.18 s | 0.999999999993 |
| GCC 13.3 Debug + TSan | 1/1 | 33.09 s | 0.999999999993 |
| Clang 18.1.3 Release | 1/1 | 3.31 s | 0.999999999993 |
| GCC Release 禁用 VNNI | 1/1 | 3.81 s | 0.999999999993 |
| GCC Release 连跑 | 10/10 | 34.72 s | 每次均通过阈值 |

测试覆盖 2048 个网格索引与 16 个缩放和偏移组合的精确点积、激活舍入、BF16、非对齐输入、空路由、重复路由、非法维度、逐 token 精度、不同线程数的输出一致性、512 轮任务计数和工作区复用。全零参考要求输出严格为零。非零参考要求余弦 ≥ 0.9995。Clang 静态分析检查了全部 9 个翻译单元，未报告问题。

GCC 与 Clang 的 VNNI 对象均反汇编确认生成 VEX `vpdpbusd`。本机另用临时测试程序将该指令替换为逐字节无符号乘有符号、每四项累加的标量实现，并在测试程序内选择 VNNI 路径。优化后单测最低余弦 0.999972271336，完整尺寸下 M=1、4、5 的最低余弦 0.999996579475。该模拟只验证数学和数据布局，未用于性能表。生产库不含强制执行不受支持指令的开关。

### Linux 复验

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release --output-on-failure -V
ctest --test-dir build-release --output-on-failure --repeat until-fail:10

cmake -S . -B build-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-Og -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -fno-pie' \
  -DCMAKE_EXE_LINKER_FLAGS=-no-pie
cmake --build build-debug -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-debug --output-on-failure -V

cmake -S . -B build/tsan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-O1 -fsanitize=thread -fno-omit-frame-pointer -fno-pie' \
  -DCMAKE_EXE_LINKER_FLAGS=-no-pie
cmake --build build/tsan -j2
TSAN_OPTIONS=halt_on_error=1 setarch "$(uname -m)" -R ctest --test-dir build/tsan --output-on-failure -V

cmake -S . -B build/clang -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build/clang -j2
ctest --test-dir build/clang --output-on-failure -V

cmake -S . -B build/avx2 -G Ninja -DCMAKE_BUILD_TYPE=Release -DIQ1S_ENABLE_AVXVNNI=OFF
cmake --build build/avx2 -j2
ctest --test-dir build/avx2 --output-on-failure -V
```

本机 GCC TSan 直接启动时遇到地址映射冲突。上述 `setarch -R` 仅影响测试进程及其子进程，不改系统设置。能直接运行 TSan 的主机可省略该前缀。Clang 使用本地临时工具链，复验时将编译器名称替换为已安装的 Clang 18 即可。静态检查对编译数据库中的每条命令保留原有宏、头文件路径及 ISA 选项，去掉 `-o` 及其参数和 `-c`，添加 `--analyze -Xanalyzer -analyzer-output=text`。

## Benchmark

在 `6a9f2f0` 和 `acc54c1` 使用相同 GCC Release 配置和命令。每次测量先在计时外执行一次，再计时 8 次，报告每次完整前向的算术平均。输入为固定 FP32 合成数据，H=7168、I=1536、top_k=8，所有 token 路由到相同的 8 个专家。每个专家使用相同内容的独立权重存储。

```sh
./build-release/iq1s_moe_bench --M 1,4,5 --threads 1,2,4 --cold-sets 4 --iterations 8
```

每个专家的三张矩阵占 `3 × H × I / 256 × 50 = 6,451,200` 字节。warm 反复使用同一个模型，工作集约 49.22 MiB。cold-4 轮换四份独立分配的模型，工作集约 196.88 MiB，预热最后一份后从第一份开始计时。两者是访问模式，无法保证缓存驻留或完全驱逐。ms/expert 等于总耗时除以 `8 × M`。有效 GB/s 根据逻辑权重字节数除以用时计算，包含缓存命中和不同 token 的重复读取，不代表内存控制器实测流量。

### 优化前 → 优化后

| M | 线程 | 模式 | ms/expert | 前向总耗时 ms | 有效 GB/s | 加速比 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | warm | 18.315 → 3.765 | 146.518 → 30.118 | 0.352 → 1.714 | 4.86× |
| 1 | 1 | cold-4 | 18.120 → 3.766 | 144.962 → 30.128 | 0.356 → 1.713 | 4.81× |
| 1 | 2 | warm | 9.829 → 2.326 | 78.634 → 18.610 | 0.656 → 2.773 | 4.23× |
| 1 | 2 | cold-4 | 9.870 → 2.334 | 78.962 → 18.669 | 0.654 → 2.764 | 4.23× |
| 1 | 4 | warm | 5.050 → 1.665 | 40.396 → 13.321 | 1.278 → 3.874 | 3.03× |
| 1 | 4 | cold-4 | 5.150 → 1.781 | 41.203 → 14.245 | 1.253 → 3.623 | 2.89× |
| 4 | 1 | warm | 15.850 → 3.755 | 507.195 → 120.156 | 0.407 → 1.718 | 4.22× |
| 4 | 1 | cold-4 | 15.851 → 3.753 | 507.243 → 120.107 | 0.407 → 1.719 | 4.22× |
| 4 | 2 | warm | 9.476 → 2.337 | 303.229 → 74.792 | 0.681 → 2.760 | 4.05× |
| 4 | 2 | cold-4 | 8.065 → 2.328 | 258.089 → 74.488 | 0.800 → 2.771 | 3.46× |
| 4 | 4 | warm | 5.099 → 1.195 | 163.179 → 38.238 | 1.265 → 5.399 | 4.27× |
| 4 | 4 | cold-4 | 5.102 → 1.203 | 163.273 → 38.503 | 1.264 → 5.362 | 4.24× |
| 5 | 1 | warm | 15.837 → 3.752 | 633.470 → 150.061 | 0.407 → 1.720 | 4.22× |
| 5 | 1 | cold-4 | 15.836 → 3.752 | 633.440 → 150.089 | 0.407 → 1.719 | 4.22× |
| 5 | 2 | warm | 9.088 → 2.332 | 363.505 → 93.291 | 0.710 → 2.766 | 3.90× |
| 5 | 2 | cold-4 | 7.977 → 2.334 | 319.095 → 93.377 | 0.809 → 2.764 | 3.42× |
| 5 | 4 | warm | 4.965 → 1.207 | 198.587 → 48.298 | 1.299 → 5.343 | 4.11× |
| 5 | 4 | cold-4 | 5.059 → 1.193 | 202.342 → 47.712 | 1.275 → 5.408 | 4.24× |

18 个组合的加速比几何平均为 **4.00×**，中位数 4.22×，范围 2.89–4.86×。每行输出的校验和在 CSV 精度下前后一致。两次完整矩阵的最低逐 token 余弦均为 0.999999999998。单线程标量 warm 参考的总耗时如下，可用于判断虚拟机的计时波动。每组配置只进行一轮八次计时，细小的冷热差异不宜外推。

| M | 基线 ms | 优化后 ms |
| ---: | ---: | ---: |
| 1 | 218.322 | 189.247 |
| 4 | 777.520 | 761.848 |
| 5 | 973.186 | 1036.987 |

### 热点与变更

基线用 GCC Release 附加链接选项 `-pg`，在单线程 M=1、四组权重、八次迭代下采样。AVX2 点积占进程采样时间的 45.69%，标量点积占 34.27%，合成权重量化占 18.24%。该统计包括初始化和标量参考。原 AVX2 点积每组执行八次标量转换和拼接，四组反复读取同一高位字。

- `GridSubBlock` 一次读取 32 个权重共用的高位字。AVX2 每组做一次八字节载入、符号扩展和向量转换，保留原 FMA 累加顺序。
- VNNI 用 `8 × (grid + 1) − (7 或 9)` 精确表示 IQ1_S 分子，再乘奇数缩放值。移除了 256 项 FP32 临时权重、二次缩放取整和重复 FP16 解码。激活仍为在线 int8 量化。该路径的原生吞吐量待验收。

## 后续验收

1. 在确认使用 DDR5、向系统暴露 AVX-VNNI 的 x86-64 主机上，先用下列 Linux 命令采集原生结果。配置阶段应启用 VNNI，标准错误应显示 `simd_path=AVX-VNNI`。确认进程成功退出、CSV 有 3 个标量行及 18 个 SIMD 行，且最低余弦 ≥ 0.9995。若末级缓存很大，可增大 `--cold-sets` 并相应增加迭代次数，另存为独立实验。

```sh
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DIQ1S_ENABLE_AVXVNNI=ON
cmake --build build/native -j2
ctest --test-dir build/native --output-on-failure -V
./build/native/iq1s_moe_bench --M 1,4,5 --threads 1,2,4 --cold-sets 4 --iterations 8 > build/native/vnni.csv
```

2. 在同一主机上按前文构建 `build/avx2`，将上条命令的可执行文件换为 `./build/avx2/iq1s_moe_bench`，输出写入 `build/avx2/avx2.csv`。确认路径为 AVX2+FMA，按 M、线程数、缓存模式逐行对照。对比时固定线程绑定、内存配置和系统负载。不同路径含不同的激活量化误差，使用余弦判定精度。

3. Windows 使用 Visual Studio x64 Native Tools 命令提示符和 Ninja 运行下列命令。当前 Linux 环境缺少原生 MSVC 和 Windows SDK。已检查 CMake 选项隔离，且以 Clang 18 的 clang-cl 模式面向 Windows x64 编译了独立的 CPUID/XGETBV 和 VEX 点积探针，确认 COFF 中的指令编码。完整的 MSVC 编译、链接和运行仍需在 Windows 上验证。

```bat
cmake -S . -B build/win -G Ninja -DCMAKE_BUILD_TYPE=Release -DIQ1S_ENABLE_AVXVNNI=ON
cmake --build build/win -j2
ctest --test-dir build/win --output-on-failure -V
build\win\iq1s_moe_bench.exe --M 1,4,5 --threads 1,2,4 --cold-sets 4 --iterations 8 > build\win\native.csv

cmake -S . -B build/win-avx2 -G Ninja -DCMAKE_BUILD_TYPE=Release -DIQ1S_ENABLE_AVXVNNI=OFF
cmake --build build/win-avx2 -j2
ctest --test-dir build/win-avx2 --output-on-failure -V
```

MSVC 仅对 SIMD 源文件设置 `/arch:AVX2`，有意对齐的缓冲区允许填充。构建探测 `<immintrin.h>` 中的 `_mm256_dpbusd_avx_epi32`。若工具链只有可能生成 EVEX 的 `_mm256_dpbusd_epi32`，CMake 会安全地省略 VNNI 内核。此时即使 CPUID 支持 VNNI，运行期仍会使用 AVX2+FMA。原生 VNNI 验收要求使用能通过 VEX 探测的编译器。
