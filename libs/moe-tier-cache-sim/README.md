# moe-tier-cache-sim

一个 MIT 许可的 C++20 三级 MoE 专家权重缓存库和离线仿真器。只需要标准库、CMake 3.20+ 与 Ninja，无需 GPU、驱动或真实权重。Tier-0 使用 VRAM 热槽，Tier-1 使用页锁定主存温槽，Tier-2 表示始终可读的 NVMe 后备权重。

[完整 80 组对比](results/default.md) · [原始计数 CSV](results/default.csv) · [逐层配额](results/default.budgets.csv) · [CPU 微基准](results/micro.csv) · [验证与交接](HANDOFF.md)

默认异构负载中，均匀 LRU 关闭预取时为 **169.039 ms/轮**。W-TinyLFU 配合非均匀配额和预取为 **131.365 ms/轮**。在 Shift 上，10 组预取实验都比各自关闭预取的配置慢。以上是给定合成轨迹与带宽模型的估算。CPU 微基准单独计时。

## 构建与运行

在仓库根目录运行。Linux 的 Release 使用默认 GCC，第二组命令使用 Clang 和 ASan/UBSan。可按本机编译器名称调整 `clang++-18`。

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release --output-on-failure
./build-release/bench/cache_bench --output build-release/default
./build-release/bench/cache_micro

cmake -S . -B build-asan -G Ninja -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DMOE_SANITIZE=ON
cmake --build build-asan -j2
ctest --test-dir build-asan --output-on-failure
```

Windows 请在已加载 MSVC 的 x64 Native Tools 命令提示符中使用 Ninja 和支持 C++20 的 Visual Studio 2022 工具链。

```bat
cmake -S . -B build-msvc -G Ninja -DCMAKE_CXX_COMPILER=cl -DCMAKE_BUILD_TYPE=Release
cmake --build build-msvc -j2
ctest --test-dir build-msvc --output-on-failure
build-msvc\bench\cache_bench.exe --output build-msvc\default
build-msvc\bench\cache_micro.exe
```

GCC/Clang 使用 `-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror`，MSVC 使用 `/W4 /WX /permissive- /utf-8`。组合 ASan/UBSan 选项支持 GCC 和 Clang。只构建静态库可在配置时加 `-DMOE_BUILD_BENCH=OFF -DBUILD_TESTING=OFF`。

## 命令行与实验设计

`cache_bench --help` 列出参数。每次运行生成四种负载 × 五种策略 × 两种配额 × 预取开关的全部组合。输出前缀的父目录须存在，同名文件将被覆盖。

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `--layers` / `--experts` / `--top-k` | 40 / 256 / 8 | 每轮层数、每层专家数、单 token 每层不同专家数 |
| `--batch` | 3 | M 在 1 到 5 之间，突发负载自行切换 |
| `--vram` / `--ram` | 1800 / 7800 | 全局互斥槽位，两者之和至多为层数乘每层专家数 |
| `--train` / `--rounds` / `--seed` | 128 / 256 / 2026 | 训练前缀、测量轮数、随机种子 |
| `--depth` / `--overlap` | 2 / 0.85 | 每条相邻层边最多预取的专家数、可用于重叠的计算比例 |
| `--expert-mib` / `--tflops` | 6.45 / 5 | 单专家大小、有效 BF16 算力 |
| `--vram-gbs` / `--h2d-gbs` / `--nvme-gbs` | 240 / 25 / 7 | 有效带宽，十进制 GB/s |
| `--output` | results | 生成 `.csv`、`.md`、`.budgets.csv` 三个文件的前缀 |

```sh
./build-release/bench/cache_bench --batch 5 --vram 1200 --ram 6400 --depth 3 --h2d-gbs 32 --nvme-gbs 5 --overlap 0.7 --output build-release/m5
```

每轮走完全部层。固定种子的 `mt19937_64` 产生潜在排名与各层独立的专家 ID 排列。同一 token 的下一层以 0.72 的概率保留每个排名，再按当前层分布补足 top-k。每个 token 内采样不重复，极端高占用下至多重抽 32 次，之后顺序寻找空位。批内不同 token 可复用专家。

| 负载 | 路由生成规则 |
|---|---|
| Zipf | 稳态，补采样的指数为 1.10 |
| Shift | 模拟编码、对话等阶段切换，每 64 轮轮换一组热点偏移，三个阶段循环 |
| Prefill-Decode | 每 64 轮的前 12 轮采用 M=5、指数 0.65，后 52 轮采用 M=1、指数 1.35 |
| Heterogeneous | 默认前 20 层指数 1.65，后 20 层指数 0.65 |

预测器、配额和固定热点只从训练前缀拟合。测量后缀从空缓存开始，包含首次加载成本。所有配置共享同一条轨迹。修改训练轮数也会改变测量区间在周期性负载中的相位。

## 库接口

作为子目录引入后链接 `moe_cache::moe_cache`。公开头文件为 [cache.hpp](include/moe_cache/cache.hpp) 和 [simulation.hpp](include/moe_cache/simulation.hpp)。下面的程序同时演示调度和离线回放。

```cpp
#include <moe_cache/simulation.hpp>
#include <array>
#include <iostream>

int main() {
    using namespace moe_cache;
    LayerCache layer(256, {45, 195}, Policy::arc);
    const std::array<Expert, 4> ids{2, 7, 2, 19};
    const Batch cold = layer.access(ids);
    const Location where = layer.locate(7);
    if (cold.nvme != 3 || where.tier != Tier::vram || !layer.valid()) return 1;

    const auto trace = generate(Workload::heterogeneous, {}, 384, 2026);
    const auto freq = histogram(trace, 128);
    const auto quotas = optimize(freq, {1800, 7800});
    Markov predictor(trace, 128);
    const auto m = simulate(trace, 128, quotas, Policy::w_tinylfu, freq, {}, &predictor, 2);
    std::cout << m.ms_per_round() << '\n';
}
```

已有合成路由可直接构造 `Trace{层数, 每层专家数, routes}`。每个 `Route` 是一层的扁平 token 路由。先存一轮的全部层，再存下一轮，位置为 `round * layers + layer`。专家 ID 从 0 开始，在各层独立编号。保留重复 ID 可以正确计算 token 级算力成本。

### 缓存语义

- `LayerCache` 构造时完成内存分配。合法的 `access`、`locate` 和 `Markov::predict` 使用预分配空间。单实例由一个线程操作。非法专家 ID 在缓存变化前抛出 `std::out_of_range`。
- `access` 先按首次出现顺序去重，再从候选队列摘下本批全部命中项。新准入项也保持 pin，所有请求处理完毕才重新入队。每个 ID 的定位、淘汰和准入是 O(1)，长度为 R 的批次为 O(R)。`valid()` 是 O(专家数 + 槽位数) 的诊断检查。
- 提升先确认准入，释放温槽后再占热槽，被替换的热专家尝试降入温层。两层始终互斥。无可用热槽时保留温副本或尝试在温层准入，都不可用时直接流式执行。容量为零和空路由均有效。返回的 `Batch` 按批次开始时的来源计数。槽号仅在对应层和对应 tier 内有效。
- LRU 使用侵入式双向队列。LFU-Aging 采用动态老化，将淘汰键设为年龄下界，用 64 个循环桶与非空位图实现常数时间选择，相对热度上限为 63。
- ARC 使用最近、频繁两个驻留队列和 B1/B2 两个只存 ID 的历史队列，历史命中调整目标大小。PinnedHot+ARC 只在热层预留静态槽，容量至少为 2 时最多预留 `max(1, floor(H/4))`，由正频率专家按频次降序、ID 升序选出，首次访问才装载。其余热槽和温层使用 ARC。
- W-TinyLFU 采用约 1/16 的 LRU 窗口，主区为 80% 保护段和其余试用段。窗口候选必须比主区受害者估频更高才获准替换。双哈希 Bloom Doorkeeper 过滤首次访问，四行 4-bit 饱和 Count-Min Sketch 估频，每 8 次采样衰减一列并清理相应过滤位。

### 配额与预取

`uniform` 轮转分配两个预算的余数。对 `optimize`，令每层去重后的训练频次降序排列。第 h 个热槽节约的 H2D 次数等于第 h 个频次，合计第 c 个驻留槽节约的 NVMe 次数等于第 c 个频次。全局最大的 H 个边际值是最大的 H+W 个边际值的子集，分别为二者计数即可同时最大化两项静态收益。同频次在层间轮转。该结论依赖等大小专家和统一传输成本，动态策略、冷启动和分布漂移都会影响回放收益。

`Markov` 在每对相邻层统计批次集合的共现次数。目标 j 的得分是所有激活源 i 中最大的 `共现(i,j) / (出现(i)+2)`。按分数降序、ID 升序挑选至少 0.60 且未驻留目标热层的专家，最多取 depth 个。训练表空间为 O((层数−1) × 专家数²)。不跨轮预测。

预取使用独立的临时执行缓冲区，容量上限是 depth 个专家，默认最多 12.9 MiB。该空间与超额路由的流式执行空间均不计入常驻槽位。预取不改缓存历史。下一层只消费一次命中的副本，其余副本立即丢弃。所有发出的拷贝均计入带宽。

## 读表与模型边界

- T0、T1、T2 共用去重需求数作分母，合计 100%（四舍五入除外）。T2 是需求缺页率。实际磁盘读次数为 `demand_disk_reads + extra_disk_reads`，实际 H2D 次数为 `ram_hits + demand_disk_reads + pf_issued - pf_useful`。
- PF 命中和冗余比例均以发出数为分母，未发出时均记 0。加速比取同一负载的均匀 LRU 关闭预取时间除以当前时间。净节省以同策略同配额关闭预取为基准，负值表示变慢。
- 令 B 为单专家字节数，U 为单层批次去重数，R 为原始路由长度。BF16 每权重 2 字节、每次使用 2 FLOP。每层计算毫秒数取 `max(R × B / (TFLOPS × 10⁹), U × B / (VRAM_GBs × 10⁶))`。传输毫秒数为 `B / 10⁶ × (H2D次数 / H2D_GBs + 磁盘读次数 / NVMe_GBs)`。
- 每条边隐藏的时间为 `min(本层计算时间 × overlap, 发给下一层的预取传输时间)`。每轮延迟为累计计算与传输时间减去隐藏时间后除以测量轮数。H2D GiB/轮使用 2³⁰ 字节换算。
- 模型把 NVMe 读取和 H2D 串行计费。降级、设备排队、D2H、调度器 CPU 时间、预测开销和非专家算子未计入延迟。结果用于比较策略，部署前应按实际设备校准有效速率。

代码和文档采用 [MIT License](LICENSE)。
