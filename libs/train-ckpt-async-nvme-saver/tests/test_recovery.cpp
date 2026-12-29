#include "support.hpp"

using namespace test;

int main() {
    TempDir dir;
    rejects([&] { CheckpointLoader::load_latest(dir.path); });
    AsyncCheckpointSaver saver({dir.path, 8});
    save(saver, 8, 88);
    save(saver, 9, 99);
    saver.close();

    const auto recent = dir.path / "step_0009.ckpt";
    const auto temp = dir.path / "step_0010.ckpt.tmp";
    const auto original = read(recent);
    write(temp, original);
    rejects([&] { CheckpointLoader::load(temp); });
    write(temp, std::span(original).first(30));
    rejects([&] { CheckpointLoader::load(temp); });
    // Even a fully valid file cannot claim a newer step by changing its name.
    fs::copy_file(recent, dir.path / "step_0011.ckpt");
    check_value(CheckpointLoader::load_latest(dir.path), 9, 99);
    for (std::size_t i = 0; i < original.size(); ++i) {
        auto changed = original;
        changed[i] ^= std::byte{0x40};
        write(recent, changed);
        rejects([&] { CheckpointLoader::load(recent); });
    }
    check_value(CheckpointLoader::load_latest(dir.path), 8, 88);

    for (const auto length : {0, 1, 63, 64, 319, 320, 324, 383}) {
        write(recent, std::span(original).first(length));
        rejects([&] { CheckpointLoader::load(recent); });
        check_value(CheckpointLoader::load_latest(dir.path), 8, 88);
    }
    auto longer = original;
    longer.push_back(std::byte{});
    write(recent, longer);
    rejects([&] { CheckpointLoader::load(recent); });
    fs::remove(dir.path / "step_0008.ckpt");
    rejects([&] { CheckpointLoader::load_latest(dir.path); });

    // A file outside the caller's memory budget is also ineligible for resume.
    write(recent, original);
    AsyncCheckpointSaver next({dir.path, 16, 2});
    const std::uint64_t value = 7;
    const auto bytes = std::as_bytes(std::span(&value, 1));
    const TensorView pair[]{{"a", DType::u64, {}, bytes}, {"b", DType::u64, {}, bytes}};
    CHECK(next.submit_snapshot(12, pair) == SubmitResult::accepted);
    next.close();
    CHECK(CheckpointLoader::load_latest(dir.path).metadata.step == 12);
    check_value(CheckpointLoader::load_latest(dir.path, {8}), 9, 99);
}
