#include "support.hpp"

#include <atomic>

using namespace test;

int main() {
    constexpr unsigned workers = 4;
    constexpr unsigned rounds = 32;
    constexpr std::uint64_t length = 4097;
    TempDir dir;
    AsyncCheckpointSaver saver({dir.path, length * 8, 1, 0});
    std::atomic<bool> start{false};
    std::atomic<unsigned> completed{0};
    std::array<std::thread, workers> trainers;
    auto pattern = [](std::uint64_t step, std::uint64_t i) {
        return step * 0x2f7863859ull + i * i;
    };
    for (unsigned id = 0; id < workers; ++id) {
        trainers[id] = std::thread([&, id] {
            std::vector<std::uint64_t> values(length);
            const TensorView tensor{"state", DType::u64, {&length, 1}, std::as_bytes(std::span(values))};
            start.wait(false);
            for (unsigned round = 0; round < rounds; ++round) {
                const auto step = 10000 + id * rounds + round;
                for (unsigned i = 0; i < length; ++i) values[i] = pattern(step, i);
                for (;;) {
                    const auto status = saver.submit_snapshot(step, {&tensor, 1});
                    if (status == SubmitResult::accepted) break;
                    CHECK(status == SubmitResult::busy);
                    std::this_thread::yield();
                }
                std::ranges::fill(values, 0);
                if (round % 11 == 10) saver.flush();
            }
            ++completed;
        });
    }
    start.store(true);
    start.notify_all();
    while (completed.load() != workers) {
        saver.flush();
        std::this_thread::yield();
    }
    for (auto& trainer : trainers) trainer.join();
    saver.close();

    for (unsigned step = 10000; step < 10000 + workers * rounds; ++step) {
        const auto result = CheckpointLoader::load(dir.path / ("step_" + std::to_string(step) + ".ckpt"));
        CHECK(result.metadata.step == step && result.tensors.size() == 1);
        std::vector<std::uint64_t> expected(length);
        for (unsigned i = 0; i < length; ++i) expected[i] = pattern(step, i);
        CHECK(std::ranges::equal(result.tensors[0].bytes, std::as_bytes(std::span(expected))));
    }
}
