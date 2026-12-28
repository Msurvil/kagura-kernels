# win-iocp-slab-bench

C++20 大文件异步随机读取器与压测工具，MIT 许可。Windows 使用原生 IOCP 和重叠 I/O，Linux 支持 `io_uring` 和 `pread`。三个文件后端和 `MockBackend` 共享同一套对齐、子块拆分、背压和结果归并逻辑。仅依赖标准库和系统 API。

## 构建与测试

需要 CMake 3.20+ 和 C++20 编译器。默认将警告当作错误。所有示例在仓库根目录执行。

### Windows x64，MSVC + Ninja

在 VS 2022 的 **x64 Native Tools Command Prompt** 运行以下一行。需要 Windows SDK 和 Ninja。构建启用 `/W4 /WX /permissive-`，链接 `kernel32`，使用 Windows 8 及以上的接口。

```bat
cmake -S . -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DSLAB_WARNINGS_AS_ERRORS=ON && cmake --build build-win -j2 && ctest --test-dir build-win --output-on-failure
```

将下面路径替换为目标 NVMe 卷上已写满的普通大文件。建议在本地 NTFS 卷运行，文件内容在测试期间保持不变。程序只读打开输入文件，结果写入构建目录。

```bat
build-win\slab_bench.exe "D:\data\weights.bin" --backend iocp --matrix --warmup 32 --requests 512 --seed 42 --compute-ms 5 --output build-win\nvme
```

### Linux，GCC 或 Clang

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DSLAB_WARNINGS_AS_ERRORS=ON
cmake --build build-release -j2
ctest --test-dir build-release --output-on-failure

cmake -S . -B build-asan -G Ninja -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DSLAB_SANITIZE=ON
cmake --build build-asan -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-asan --output-on-failure
```

- 将 `clang++-18` 换成本机编译器名称即可。CMake 检测 Linux 系统头文件，`-DSLAB_ENABLE_URING=OFF` 可关闭 ring 后端。内核、沙箱或文件系统不支持指定模式时，相应 Linux 测试会报告跳过。
- `-DSLAB_BUILD_BENCH=OFF -DBUILD_TESTING=OFF` 只构建静态库。其他 CMake 工程可通过 `add_subdirectory` 引入并链接 `slab_io`。Windows 和 Linux 之外的平台仅支持 Mock。

## 读取示例

提交返回已接收的前缀长度。池满时保留剩余请求，处理完至少一个结果后再提交。

```cpp
#include <slab_io/slab_reader.hpp>
#include <array>
#include <cstdio>

void read_slabs(const std::filesystem::path& file) {
    using namespace slab_io;
    SlabReader reader(file, {.max_read_size = 8 * 1024 * 1024, .buffer_count = 4,
                             .max_qd = 4, .sub_split = 2});
    const std::array<ReadReq, 3> requests{{
        {10, 4095, 6920602}, {11, 123456789, 7864320}, {12, 8191, 4098}
    }};
    auto pending = std::span<const ReadReq>(requests);
    auto consume = [](Completion item) {
        if (item.error()) throw std::system_error(item.error());
        std::printf("id=%llu bytes=%zu\n",
                    static_cast<unsigned long long>(item.request().id), item.bytes().size());
        // 在此使用 item.bytes()，离开作用域时自动归还缓冲区。
    };
    while (!pending.empty()) {
        pending = pending.subspan(reader.submit_batch(pending));
        if (!pending.empty()) consume(std::move(reader.wait_one().value()));
    }
    reader.wait_all(consume);
}
```

### 并发与所有权

- 每个 reader 由一个线程调用。构造时一次性分配对齐存储、任务描述符、工作队列和完成队列。提交会复制请求描述符，调用方可立即复用请求数组。
- `max_qd` 是实际并发子读的上限，范围 1–32。未指定时沿用 `queue_depth`（默认 4）。`buffer_count` 按整块计，零表示等于 QD，显式值至少为 QD。额外的槽可供排队预取。已提交的请求和仍持有的完成对象各占一个槽，错误结果也占槽。池满时提交返回零，调用方无需阻塞等待空槽。
- `outstanding()` 只统计尚未交付的请求。已交付但未释放的槽不计入 `available()`。只要 reader 仍在，稳态提交、等待、轮询和回收均无需堆分配。用户回调和异常处理的开销由调用方控制。
- `Completion` 只能移动。可以把它交给其他线程，也可以在销毁 reader 后继续读取。它持有共享池的所有权。调用 `release()`、被移动赋值覆盖或析构后，原视图不可再用。移动构造时视图的所有权随对象转移。最后一个持有者负责释放整个池。
- 销毁 reader 时，已启动的 I/O 会安全结束，未交付的结果会被丢弃。需要处理所有错误时请先排空请求。

| 操作 | 语义 |
| --- | --- |
| `poll_completed()` | 非阻塞取一个结果，尚无结果时返回空 `optional` |
| `poll_completed(fn)` | 逐项交付当前可取的结果，返回数量 |
| `wait_one()` | 等待任一结果，没有未交付请求时返回空 |
| `wait_one(id)` | 等待该 ID 的首个结果，保留其他结果，ID 不存在时立即返回空 |
| `wait_all()` | 等到所有结果就绪，保留它们供后续轮询 |
| `wait_all(fn)` | 逐项等待并交付，回调获得可移动的 `Completion` |

回调在调用线程执行。请勿从回调中重入同一 reader。回调抛出异常时，当前结果按通常的 C++ 生命周期释放，其余结果仍可获取。使用唯一 ID 可准确跟踪每个请求。按 ID 获取需要线性查找，吞吐敏感的循环可以直接按完成顺序处理。

### 对齐与拆分

用 `reader.alignment()` 取得对齐粒度 A。Linux 和 Mock 使用 4096。Windows 优先用 `GetFileInformationByHandleEx(FileStorageInfo)` 查询逻辑与物理扇区，取各项与 4096 的最大值。查询不可用时用 `GetVolumePathNameW` 和 `GetDiskFreeSpaceW` 查询卷的逻辑扇区。

- `head = offset % A`，实际区间从 `offset - head` 开始，长度为 `round_up(head + length, A)`。每槽预留 `stride = round_up(max_read_size + A - 1, A)` 字节。
- `sub_split` 允许 1、2、4，默认 1。按扇区数均分实际区间，余数从第一段起分配，每段至少一个扇区。各段直接写入同一槽的不同区间。每个 slab 最多派发 `min(sub_split, 扇区数)` 个物理读，超出 QD 的部分排队。QD 为 1 时逐段执行。
- 每段都要覆盖自己的有效区间。即使早期子读失败，也等其余子读结束后才交付一次结果。成功时 `bytes()` 恰好包含从 `head` 开始的 `length` 个字节，无需拼接复制。
- Windows 自有池使用 `VirtualAlloc` 和 `VirtualFree`。可通过 `ReaderOptions::pinned_buffer` 传入外部已注册的连续可写 `std::span<std::byte>`，首地址须按 A 对齐且长度至少为 `stride * buffer_count`。空视图使用自有池。外部存储由调用方负责注册和释放，必须保持独占、有效，直到 reader 和所有派生的 `Completion` 都已释放。

| 情况 | 结果 |
| --- | --- |
| 长度为零或超过 `max_read_size` | `invalid_argument` |
| 偏移或逻辑区间终点超过有符号 64 位范围 | `value_too_large` |
| 读到的字节覆盖了逻辑区间，但最后的补齐字节超出 EOF | 成功 |
| 短读导致逻辑区间不完整 | `result_out_of_range`，视图为空 |
| 内核读取失败 | 传递相应系统错误，视图为空 |

无效请求和读取错误均按 ID 逐项交付。构造参数错误、打开文件失败以及 IOCP 或 `io_uring` 控制调用异常会直接抛出异常。遇到运行时控制调用失败时，应销毁并重新创建 reader。

### 后端与取消

- Windows 的 `Backend::automatic` 和 `Backend::iocp` 使用 `CreateFileW`，默认启用 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS`。设置 `direct_io = false` 可去掉无缓冲标志。
- 每个在途槽有固定地址的 `OVERLAPPED` 和独立事件。`ERROR_IO_PENDING` 始终等待完成包。同步成功时，仅当系统成功启用 `FILE_SKIP_COMPLETION_PORT_ON_SUCCESS` 才立即归还槽。可设 `skip_completion_on_success = false` 强制使用完成包。每次 `GetQueuedCompletionStatusEx` 最多取 32 个包，逐项检查 `GetOverlappedResult`。析构丢弃未发出的任务，调用 `CancelIoEx` 后排空完成包。完成端口异常时逐槽等待。
- Linux 的 `Backend::automatic` 检查 ring 初始化及 `IORING_OP_READ` 支持，失败时退回 `pread`。显式指定 `Backend::io_uring` 会报告初始化错误。`Backend::pread` 使用 QD 个固定工作线程。默认使用 `O_DIRECT`，可设 `direct_io = false`。通过 `reader.backend()` 查看实际后端。
- IOCP 和 ring 在用户线程收割时补交排队的读。较长队列需要调用轮询或等待函数推进。各后端均在释放缓冲区前结束在途 I/O。
- `SlabReader(MockBackend{source, schedule}, options)` 读取调用方持有的只读内存。可选的 `noexcept` 回调按每个物理子读接收原始请求和从零开始的派发序号，返回 `MockPlan{delay_ticks, error, max_bytes}`。最后一项可注入短读。默认延迟按 4、3、2、1 循环，同一时刻按派发顺序完成。轮询无就绪子读时推进一个虚拟时钟单位，阻塞等待跳到下一次完成，可用 `mock_ticks()` 取值。

## 基准与字节校验

`--matrix` 一次扫描 72 组，分别为 6.6、7.2 MiB × 批量 1、2、4 × QD 1、2、4、8 × 拆分 1、2、4。可用逗号分隔的列表覆盖任一维度。下列两条命令分别运行完整矩阵和自定义小样本。

```sh
./build-release/slab_bench sample.bin --backend io_uring --matrix --requests 64 --warmup 8 \
  --seed 42 --compute-ms 5 --output build-release/linux-matrix
./build-release/slab_bench sample.bin --backend pread --slab-mib 6.6,7.2 --batch-size 2 \
  --qd 2,4 --sub-split 1,2,4 --requests 32 --warmup 4 --format md
```

- `--backend auto|iocp|pread|io_uring` 选择后端，`--buffered` 启用页缓存。`--slab-mib` 按 MiB 换算并四舍五入到字节，也可用 `--bytes` 指定精确字节数。仅显式使用 `--prefetch` 时进入第一阶段的滚动窗口模式，保留旧版 CSV 和微秒指标，该模式不做字节校验。
- `--format csv|json|md` 控制标准输出。`--output PREFIX` 在已有目录中同时写入 `PREFIX.csv`、`PREFIX.json`、`PREFIX.md`。同名报告会被覆盖。输入文件应避免稀疏空洞和并发写入。
- `--requests` 和 `--warmup` 按 slab 计数，最后一批可不足。每个尺寸重用同一随机偏移序列。一次提交一批，整批交付后再进入下一批。QD 大于这一批的物理读总数时，多余的槽会空闲。
- 单块延迟从提交前计到取出该结果，批次延迟计到最后一块交付。按最近秩报告 p50/p95/p99，单位 ms。纯 I/O 吞吐以有效载荷字节除以批次用时之和，1 GB = 10⁹ 字节。统计不含预热、校验、排序和报告写入。
- 每批计时结束后保留原始结果，用独立的缓冲文件流按偏移重读并逐字节比对，同时检查 ID、长度和重复交付。任一失败均以非零状态退出。CSV/JSON 分列记录纯 I/O、预热、流水线的校验字节数。Markdown 显示纯 I/O 校验量。校验会影响后续缓存和设备状态，尤其是缓冲模式。
- `--compute-ms N`（N > 0）把相同请求再跑一遍。每步预取下一层的一批数据，当前线程忙等 N ms 模拟本层计算，其间不轮询，随后等待整批。记录每步平均实测计算、剩余等待及总耗时。隐藏率为 `clamp(1 - (流水线总耗时 - 实测计算总耗时) / 纯 I/O 总耗时, 0, 1)`，以百分比输出。提交开销算作未隐藏时间。该比值受两遍设备负载差异影响。未启用模拟时流水线字段为零。

## 测试覆盖

Mock、Linux 和 Windows 文件测试分别覆盖三种拆分、未对齐偏移、跨扇区、尾部补齐与 EOF、按 ID 获取、轮询、随机批次、外部存储、池满恢复、无效请求和快速析构。每种拆分有 50 轮重复创建与销毁。文件测试在支持稀疏文件时还覆盖 300 GiB 附近的 64 位偏移。Windows 测试检查两种同步完成策略和进程句柄计数。Mock 可控地制造乱序、部分失败与中间短读。

Linux GCC/Clang 非 sanitizer 测试统计链接到测试程序的堆分配释放调用，每种拆分的 1024 次稳态随机读取要求计数不变。该检查不追踪动态库内部或内核分配。矩阵冒烟测试使用小尺寸文件验证 72 组输出、校验量、分位数顺序和流水线指标。

## Linux 实测

[完整 Markdown 表](bench/results/linux-matrix.md) · [CSV](bench/results/linux-matrix.csv) · [JSON](bench/results/linux-matrix.json) · [第一阶段历史 CSV](bench/results/linux-sample.csv)

Linux 6.8 x86-64、GCC 13.3 Release、`io_uring` + `O_DIRECT`，使用 256 MiB 已写满的随机文件。运行上面的完整矩阵命令，每组预热 8 次，再对同一序列分别做 64 次纯读取和 64 次带计算预取。72 组全部通过。两遍各逐字节校验 33,339,684,096 字节，加上预热共 70,846,828,704 字节。跨配置吞吐中位数为 0.405 GB/s，5 ms 计算下隐藏率中位数为 14.35%。

| 尺寸 | 本次最高吞吐的批量 / QD / 拆分 | GB/s | 批次 p50 / p95 / p99 ms | 单块 p50 / p95 / p99 ms |
| --- | --- | ---: | --- | --- |
| 6.6 MiB | 4 / 8 / 2 | 0.417 | 65.25 / 72.67 / 72.67 | 50.29 / 68.51 / 72.67 |
| 7.2 MiB | 4 / 4 / 4 | 0.435 | 69.69 / 76.85 / 76.85 | 40.71 / 70.54 / 76.85 |

每组只有 16 到 64 个批次，最近秩 p99 等于该组最大值。上述样本只描述这台 Linux 机器的短测。选择部署参数时，请在目标设备用更大的文件、更多批次和多轮重复测量，单独评估尾延迟。
