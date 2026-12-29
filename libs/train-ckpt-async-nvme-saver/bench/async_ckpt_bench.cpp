#include "internal.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;
using namespace ckpt;

struct RunDirectory {
    fs::path path;
    explicit RunDirectory(const fs::path& parent)
        : path(parent / ("ckpt-bench-" + std::to_string(Clock::now().time_since_epoch().count()))) {
        if (!fs::create_directory(path)) throw std::runtime_error("Benchmark directory conflict");
    }
    ~RunDirectory() {
        std::error_code error;
        fs::remove_all(path, error);
        if (error) std::cerr << "Could not remove " << path << '\n';
    }
};

struct Measurement {
    Milliseconds trainer{};
    Milliseconds retry{};
    Milliseconds elapsed{};
};

void require_accepted(SubmitResult status) {
    if (status != SubmitResult::accepted) throw std::runtime_error("Benchmark snapshot rejected");
}

Measurement synchronous(const SaverOptions& options, std::span<const TensorView> tensors,
                        unsigned rounds) {
    // Run the exact same staging and commit code on the training thread.
    detail::Slot slot(options);
    auto save = [&](unsigned step) {
        require_accepted(slot.stage({step}, tensors));
        slot.commit(options);
    };
    save(0);
    const auto begin = Clock::now();
    for (unsigned i = 1; i <= rounds; ++i) save(i);
    const auto elapsed = Clock::now() - begin;
    return {elapsed, {}, elapsed};
}

Measurement asynchronous(const SaverOptions& options, std::span<const TensorView> tensors,
                         unsigned rounds) {
    AsyncCheckpointSaver saver(options);
    require_accepted(saver.submit_snapshot(0, tensors));
    saver.flush();
    Measurement result;
    const auto begin = Clock::now();
    for (unsigned i = 1; i <= rounds; ++i) {
        const auto requested = Clock::now();
        for (;;) {
            const auto start = Clock::now();
            const auto status = saver.submit_snapshot(i, tensors);
            const auto finish = Clock::now();
            if (status == SubmitResult::busy) {
                // Model a saturated source. A trainer can instead skip this step.
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                continue;
            }
            if (status == SubmitResult::failed) saver.flush();
            require_accepted(status);
            result.trainer += finish - start;
            result.retry += start - requested;
            break;
        }
    }
    saver.flush();
    result.elapsed = Clock::now() - begin;
    saver.close();
    return result;
}

void run(const fs::path& parent, unsigned mib, unsigned rounds) {
    const std::size_t size = static_cast<std::size_t>(mib) << 20;
    std::vector<std::uint32_t> storage(size / 4);
    std::uint32_t state = 12345;
    for (auto& word : storage) {
        state = state * 1664525u + 1013904223u;
        word = 0x3f000000u | (state >> 9);
    }
    const auto bytes = std::as_bytes(std::span(storage));
    const std::uint64_t count = storage.size() / 4;
    const std::uint64_t shape[]{3, count};
    const TensorView tensors[]{
        {"adapter.weights", DType::f32, {&count, 1}, bytes.first(size / 4)},
        {"optimizer.state", DType::f32, shape, bytes.subspan(size / 4)}
    };
    for (bool async : {false, true}) {
        RunDirectory directory(parent);
        const SaverOptions options{directory.path, size, 2, 2};
        auto m = async ? asynchronous(options, tensors, rounds) : synchronous(options, tensors, rounds);
        const auto last = CheckpointLoader::load_latest(directory.path);
        if (last.metadata.step != rounds || last.tensors.size() != 2 ||
            !std::ranges::equal(last.tensors[0].bytes, tensors[0].bytes) ||
            !std::ranges::equal(last.tensors[1].bytes, tensors[1].bytes))
            throw std::runtime_error("Checkpoint verification failed");

        const double mb = static_cast<double>(size) * rounds / 1e6;
        std::cout << std::setw(5) << mib << std::setw(8) << (async ? "async" : "sync")
                  << std::setw(14) << m.trainer.count() / rounds
                  << std::setw(13) << m.retry.count() / rounds
                  << std::setw(14) << 1000 * mb / m.elapsed.count() << std::endl;
    }
}
} // namespace

int main(int argc, char** argv) try {
    const auto parent = argc > 1 ? fs::path(argv[1]) : fs::current_path();
    unsigned rounds = 6;
    if (argc > 2) {
        const std::string_view arg(argv[2]);
        const auto end = arg.data() + arg.size();
        const auto parsed = std::from_chars(arg.data(), end, rounds);
        if (argc > 3 || parsed.ec != std::errc{} || parsed.ptr != end ||
            rounds == 0 || rounds > 1000000)
            throw std::invalid_argument("Usage: async_ckpt_bench [directory] [rounds 1..1000000]");
    }
    std::cout << "Directory " << parent << ", " << rounds << " checkpoints after warmup\n"
              << "  MiB    mode    trainer_ms     retry_ms    write_MB/s\n"
              << std::fixed << std::setprecision(2);
    for (auto mib : {64u, 128u, 256u}) run(parent, mib, rounds);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
