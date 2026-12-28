# 第二、三阶段交接

## 已完成的工作

基线为 `4c2d9c7`。实现、测试、报告和 README 在提交 `68426e40999fb0130f5926ea2723e1abd096b281` 中。本文件单独提交，最新提交可用 `git log -1 --format=%H` 取得。

- 新增 `src/win32_iocp_backend.cpp`，修改 `CMakeLists.txt`。Windows 平台独立编译，使用无缓冲重叠读、批量 IOCP、逐槽错误检查和取消排空。
- 修改 `include/slab_io/slab_reader.hpp`、`src/engine.hpp`、`src/slab_reader.cpp`、`src/linux_backend.cpp`、`src/uring_backend.cpp`、`src/mock_backend.cpp`。统一物理 QD 和整块交付，按扇区拆成最多 1、2、4 段，支持外部已注册存储。
- 修改 `tests/slab_tests.cpp`，新增 `tests/bench_matrix.cmake`。覆盖每种拆分的 1024 次随机读取、50 轮快速析构、短读、乱序、错误、池满恢复及报告一致性。
- 修改 `bench/slab_bench.cpp` 和 `README.md`，新增 `bench/results/linux-matrix.csv`、`bench/results/linux-matrix.json`、`bench/results/linux-matrix.md` 和 `HANDOFF.md`。

## 验证记录

Linux 6.8 x86-64，CMake 3.28.3，Ninja，所有构建均为 `-j2`。默认开启警告即错误。以下前三套均 12/12 通过、零跳过。GCC 13.3 Release 用时 5.15 s，Clang 18.1.3 Release 用时 5.04 s，Clang Debug + ASan/UBSan 用时 32.39 s。关闭 ring 的附加构建有 10 项通过，2 项显式 ring 测试跳过。

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DSLAB_WARNINGS_AS_ERRORS=ON
cmake --build build-release -j2
ctest --test-dir build-release --output-on-failure

cmake -S . -B build-clang -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++-18 -DSLAB_WARNINGS_AS_ERRORS=ON
cmake --build build-clang -j2
ctest --test-dir build-clang --output-on-failure

cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DSLAB_SANITIZE=ON -DSLAB_WARNINGS_AS_ERRORS=ON
cmake --build build-asan -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-asan --output-on-failure

cmake -S . -B build-pread -G Ninja -DCMAKE_BUILD_TYPE=Release -DSLAB_ENABLE_URING=OFF -DSLAB_WARNINGS_AS_ERRORS=ON
cmake --build build-pread -j2
ctest --test-dir build-pread --output-on-failure
```

Clang 静态分析无诊断。Windows x64 的 MinGW 交叉编译与链接成功，CTest 枚举 10 项。已核对可执行文件导入 IOCP、取消、文件查询、内存分配与释放等 API。此处没有运行 Windows 二进制。

```sh
clang++-18 --analyze -std=c++20 -Iinclude -D_FILE_OFFSET_BITS=64 -DSLAB_HAS_URING=1 -Xanalyzer -analyzer-output=text src/slab_reader.cpp src/mock_backend.cpp src/linux_backend.cpp src/uring_backend.cpp bench/slab_bench.cpp
cmake -S . -B build-win -G Ninja -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++-posix -DCMAKE_BUILD_TYPE=Release
cmake --build build-win -j2
ctest --test-dir build-win -N
x86_64-w64-mingw32-objdump -p build-win/slab_tests.exe
```

### 256 MiB 文件实测

在 GCC Release 构建后运行。下列命令把新报告写入构建目录，保留提交中的原始样本。

```sh
dd if=/dev/urandom of=build-release/sample.bin bs=1M count=256 conv=fsync status=none
./build-release/slab_bench build-release/sample.bin --backend io_uring --matrix --requests 64 --warmup 8 --seed 42 --compute-ms 5 --output build-release/linux-matrix
```

- 整体用时 185.769 s。72 组参数无缺失、无重复，CSV 和 JSON 各列相符。两遍各校验 33,339,684,096 字节，预热校验 4,167,460,512 字节，总计 70,846,828,704 字节，零差异。
- 72 组吞吐中位数 0.405308 GB/s，最高 0.434617 GB/s（7.2 MiB、批量 4、QD 4、拆分 4）。最高吞吐组批次 p50/p95/p99 为 69.689/76.853/76.853 ms，单块为 40.713/70.543/76.853 ms。5 ms 计算下各组隐藏率中位数 14.35%。
- 各组只有 16–64 批，p99 为最大值。逐字节校验在计时区间外进行，独立的参考读取会影响缓存与后续设备负载。

## 当前状态与后续工作

实现提交后 `git status --short --ignored` 为空。五个临时构建目录与 256 MiB 样本均已删除。外部 `pinned_buffer` 是借用视图，存储须覆盖所有结果的生命周期。`max_qd` 限制物理读，未指定时使用原有 `queue_depth`。用户线程收割 IOCP 或 ring 时才会补交排队的子读，模拟计算期间不会主动推进队列。

1. 在原生 Windows x64 的 VS 2022 开发者命令提示符运行 README 的 Ninja 构建和 CTest 命令。优先确认 `auto_direct`、`iocp_direct` 与两种缓冲模式，检查两种同步完成通知策略、EOF 尾读、50 轮取消后的句柄计数及大偏移稀疏文件。
2. 在目标 NVMe 卷上按 README 运行 `--backend iocp --matrix --compute-ms 5 --requests 512`。使用足量实写数据和多轮重复，另存报告，独立评估 Windows 的吞吐、尾延迟及计算重叠效果。
