# moe-tier-cache-sim 交接记录

## 当前状态

本地分支 `main`，完整实现、测试和基准数据位于提交 `e041e2be8df226d30441024498b7c2e10037a5c4`。该提交后的 `git status --short` 为空。下一提交只加入本文档，可用 `git rev-parse HEAD` 获取包含本文档的提交号。已清理本次生成的所有构建目录，未推送远端。

根目录原有的 `AGENTS.md` 与 `LICENSE` 原样纳入首次提交。新增文件如下。

| 位置 | 内容 |
|---|---|
| `.gitignore`、`CMakeLists.txt`、`README.md`、`HANDOFF.md` | 构建、测试入口、使用说明和交接 |
| `include/moe_cache/cache.hpp`、`src/cache.cpp` | 互斥驻留、槽位管理、批量 pin 和五种策略 |
| `include/moe_cache/simulation.hpp`、`src/trace.cpp`、`src/simulation.cpp` | 工作负载、配额、预测和时延计量 |
| `bench/cache_bench.cpp`、`bench/cache_micro.cpp` | 80 组仿真、CPU 热路径微基准 |
| `tests/test.hpp`、`tests/unit.cpp`、`tests/fuzz.cpp`、`tests/allocations.cpp`、`tests/matrix.cmake` | 单元、状态机、分配计数、输出一致性测试 |
| [default.csv](results/default.csv)、[default.md](results/default.md)、[default.budgets.csv](results/default.budgets.csv)、[micro.csv](results/micro.csv) | 完整指标与原始计数、对比表、逐层配额、CPU 实测计时 |

## 公共 API

所有符号位于 `moe_cache` 命名空间，CMake 目标为 `moe_cache::moe_cache`。可直接运行 [README 的完整例子](README.md#库接口)。

| 接口 | 契约 |
|---|---|
| `LayerCache(n, Budget{hot,warm}, policy, frequencies)` | 每层独立、可移动、不可复制。两种容量之和不超过 n。可选频率表为空时静态热点策略回退到 ARC |
| `access(route)`、`locate(id)` | 分别返回批次开始时的去重来源数和当前 tier、局部槽号。磁盘使用 `no_slot`。非法 ID 在缓存变化前抛异常 |
| `capacity()`、`used()`、`experts()`、`valid()` | 查询容量与占用，检查空闲链、队列、槽位反向索引、互斥和策略约束 |
| `generate(workload, shape, rounds, seed)`、`Trace::at(r,l)` | 生成或访问逐轮逐层的合成路由。原始输入中的重复项用于计算算力开销 |
| `histogram(trace, train)`、`uniform(layers,n,total)`、`optimize(freq,total)` | 在训练前缀按批次统计，输出每层 VRAM 和 RAM 槽位。优化器对等大小、静态频率目标精确最优 |
| `Markov(trace, train)`、`predict(layer, active, next, output)` | 对相邻层建表，写入调用方提供的有界输出区并返回个数。无最后一层到第一层的预测 |
| `simulate(trace, start, budgets, policy, freq, hw, predictor, depth)` | 从空缓存回放后缀。预测器指针为空时关闭预取。指标包括 `requests()`、`h2d()`、`disk_reads()`、`h2d_gib_per_round(hw)` 和 `ms_per_round()` |

## 验证记录

Linux 使用 CMake 3.28.3 和 Ninja 1.11.1。下列四组配置均执行了构建和完整 CTest。编译警告均按错误处理。

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake -S . -B build-clang -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++-18
cmake -S . -B build-gcc-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DMOE_SANITIZE=ON
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DMOE_SANITIZE=ON -DCMAKE_CXX_COMPILER=clang++-18
for dir in build-release build-clang build-gcc-asan build-asan; do
  cmake --build "$dir" -j2 && ctest --test-dir "$dir" --output-on-failure || exit 1
done
cmake -S . -B build-win -G Ninja -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++ -DCMAKE_BUILD_TYPE=Release
cmake --build build-win -j2
for file in src/*.cpp bench/*.cpp; do
  clang++-18 --analyze -std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror -Iinclude -Xanalyzer -analyzer-output=text "$file" || exit 1
done
```

| 工具链 | 结果 |
|---|---|
| GCC 13.3 Release | CTest 5/5，0.30 s |
| Clang 18.1 Release | CTest 5/5，0.31 s |
| GCC 13.3 Debug + ASan/UBSan | CTest 5/5，5.53 s，无消毒器报告 |
| Clang 18.1 Debug + ASan/UBSan | CTest 5/5，6.19 s，无消毒器报告 |
| MinGW-w64 GCC 13 | Windows x64 静态库、两个 CLI 和三个测试程序均交叉编译成功，未运行 |
| Clang 18 静态分析 | 五个库与基准翻译单元，零报告 |

- `unit` 覆盖各策略的特定访问序列、空路由、零容量、满容、非法输入、手算的预取收益与损失，并穷举两层各三个专家的可行预算和分配，核对离线最优值。
- `fuzz` 执行 5 × 128 × 320 = 204,800 批，独立快照核对访问来源、pin、占用和槽位唯一性，第二实例同步验证复现性。
- `allocations` 对 5,120 次预测和 5,120 次缓存访问计数，合法热路径上 C++ 普通及对齐堆分配共 0 次。
- `matrix` 两次运行小矩阵，逐字节比较三份输出并核对流量恒等式。`invalid_input` 检查拒绝零测量轮数。
- 关闭基准和测试后，以独立 CMake 项目通过 `add_subdirectory` 编译 README 示例，输出 131.365。另跑单层、零训练、零预算及 M=5 自定义带宽，两次各完成 80 组。

## 实跑结果

```sh
./build-release/bench/cache_bench --output results/default
./build-clang/bench/cache_bench --output build-clang/default
for ext in csv md budgets.csv; do
  cmake -E compare_files "results/default.$ext" "build-clang/default.$ext" || exit 1
done
./build-release/bench/cache_micro > results/micro.csv
```

默认使用种子 2026，40 层 × 256 个专家，top-k 8，常规 M=3，1800 个 VRAM 槽和 7800 个 RAM 槽。训练 128 轮，冷启动测量 256 轮。每个专家 6.45 MiB，有效算力 5 TFLOP/s，VRAM、H2D 和 NVMe 分别为 240、25 和 7 GB/s，重叠比例 0.85，预取深度 2。两种 Release 编译器的三份仿真输出逐字节相同。用原始计数独立复算 80 行的比例、流量、延迟、加速比和净节省，误差均低于 0.000001。

### 均匀配额、关闭预取的模型延迟

单位为 ms/轮。每层 45 个热槽、195 个温槽。

| 负载 | LRU | LFU-Aging | ARC | W-TinyLFU | PinnedHot+ARC |
|---|---:|---:|---:|---:|---:|
| Zipf | 170.154 | 164.631 | 160.647 | 149.182 | 158.232 |
| Shift | 178.369 | 178.115 | 171.392 | 185.356 | 177.274 |
| Prefill-Decode | 129.421 | 126.242 | 125.891 | 118.833 | 123.532 |
| Heterogeneous | 169.039 | 165.027 | 161.831 | 152.423 | 158.605 |

### 各负载在 20 种配置中的最低模型延迟

加速比的分子为上表同一行的 LRU 时间。T0、T1 和 T2 均以去重需求为分母。

| 负载 | 策略 | 配额 | 预取 | T0 % | T1 % | T2 % | H2D GiB/轮 | ms/轮 | 加速比 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Zipf | W-TinyLFU | 均匀 | 开 | 60.751 | 33.559 | 5.690 | 2.064 | 138.746 | 1.226× |
| Shift | ARC | 均匀 | 关 | 53.496 | 39.928 | 6.576 | 2.308 | 171.392 | 1.041× |
| Prefill-Decode | W-TinyLFU | 均匀 | 开 | 56.394 | 35.214 | 8.392 | 1.504 | 114.881 | 1.127× |
| Heterogeneous | W-TinyLFU | 优化 | 开 | 59.745 | 35.319 | 4.936 | 2.032 | 131.365 | 1.287× |

### 配额和预取分别带来了什么

固定 LRU 并关闭预取，直接比较需求缺页。下降量以均匀值减优化值，负数表示缺页增加。

| 负载 | 均匀 T2 % | 优化 T2 % | 下降百分点 |
|---|---:|---:|---:|
| Zipf | 5.6775 | 5.7206 | −0.0431 |
| Shift | 6.5674 | 6.5684 | −0.0010 |
| Prefill-Decode | 8.3479 | 8.3658 | −0.0179 |
| Heterogeneous | 6.2525 | 4.9368 | 1.3157 |

- 异构负载中，前 20 层平均分到 31 个热槽、193 个温槽，后 20 层平均为 59 和 197。较平坦的后半段得到更多覆盖，LRU 的 T2 需求缺页相对减少 21.04%。其他负载的结果显示，训练频率的轻微差别未必能推广到后缀。
- 异构 W-TinyLFU 使用优化配额时，预取 15,486 次，命中 11,450 次，命中率 73.938%，冗余率 26.062%。额外磁盘读 293 次。每轮隐藏 14.826 ms，扣除冗余开销后净省 9.455 ms。H2D 从 1.932 增至 2.032 GiB/轮。
- Shift 在训练结束后立即进入第三个热点阶段。固定的转移表使 10 种策略和配额组合均受损，多耗 0.965 到 3.397 ms/轮。均匀 ARC 的预取命中率只有 29.957%。其余三个负载各有 10 组正收益。

### CPU 微基准

GCC Release，单层 256 个专家、45/195 槽、M=3、top-k 8。预生成 4,096 批 Zipf 路由并预热一遍，计时 32 遍，每个策略共 131,072 批。仅计 `access` 和校验和累加，实际时间随主机负载改变。

| 策略 | ns/批 | ns/去重专家 | 校验和 |
|---|---:|---:|---:|
| LRU | 450.68 | 23.54 | 10526112 |
| LFU-Aging | 538.11 | 28.11 | 10055776 |
| ARC | 524.60 | 27.41 | 9821152 |
| W-TinyLFU | 1142.76 | 59.70 | 9135628 |
| PinnedHot+ARC | 535.45 | 27.97 | 9654368 |

## 边界和后续验证顺序

1. 当前 Linux 主机没有原生 MSVC。Windows 上优先按 README 的 x64 命令构建并运行 CTest，核对 `/W4 /WX /permissive-`。已完成的 MinGW 检查只覆盖交叉编译和链接。
2. 仿真采用等大小专家、冷启动和单步预取缓冲。默认缓冲上限 12.9 MiB，独立于常驻配额。延迟模型未覆盖 D2H、设备排队、CPU 预测和非专家算子。若用于选型，先在目标平台校准有效速率，并保留关闭预取的对照组。
3. 如继续研究 Shift，优先比较固定模型与仅用已完成轮次更新的转移表，逐阶段记录冗余流量。保持测量后缀隔离，禁止使用未来路由调参。
