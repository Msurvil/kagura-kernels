#include "support.hpp"

using namespace test;

int main() {
    TempDir dir;
    auto bad_options = [](SaverOptions options) {
        try {
            AsyncCheckpointSaver saver(options);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("Accepted invalid capacity");
    };
    bad_options({dir.path, 0});
    bad_options({dir.path, 1, 0});
    bad_options({dir.path, 1, max_tensor_count + 1});
    bad_options({dir.path, SIZE_MAX, 1});
    bad_options({{}, 1});

    AsyncCheckpointSaver saver({dir.path, 8, 2});
    const std::array<std::byte, 9> data{};
    const std::uint64_t nine[]{9};
    const std::uint64_t overflow[]{UINT64_MAX / 2 + 1, 2};
    const std::uint64_t zero[]{UINT64_MAX, 3, 0};
    const std::uint64_t dims[]{1, 1, 1, 1, 1, 1, 1, 1, 1};
    const auto scalar = std::span(data).first(8);
    auto invalid = [&](TensorView t) {
        CHECK(saver.submit_snapshot(0, {&t, 1}) == SubmitResult::invalid);
    };
    invalid({"", DType::u64, {}, scalar});
    invalid({std::string_view("a\0b", 3), DType::u64, {}, scalar});
    invalid({std::string(129, 'a'), DType::u64, {}, scalar});
    invalid({"t", static_cast<DType>(0), {}, scalar});
    invalid({"t", static_cast<DType>(255), {}, scalar});
    invalid({"t", DType::u64, dims, scalar});
    invalid({"t", DType::u64, {}, data});
    invalid({"t", DType::u8, overflow, {}});
    invalid({"t", DType::u8, zero, data});
    invalid({"t", DType::u32, {}, {}});
    CHECK(saver.submit_snapshot(0, {}) == SubmitResult::invalid);
    const TensorView t{"t", DType::u32, {}, scalar.first(4)};
    TensorView repeats[]{t, t, t};
    CHECK(saver.submit_snapshot(0, {repeats, 2}) == SubmitResult::invalid);
    CHECK(saver.submit_snapshot(0, repeats) == SubmitResult::too_large);
    repeats[1] = {"other", DType::u64, {}, scalar};
    CHECK(saver.submit_snapshot(0, {repeats, 2}) == SubmitResult::too_large);
    TensorView excess{"long", DType::u8, nine, data};
    CHECK(saver.submit_snapshot(0, {&excess, 1}) == SubmitResult::too_large);

    const std::string longest(128, 'x');
    const TensorView valid[]{
        {longest, DType::u64, {dims, 8}, scalar},
        {"empty", DType::u8, zero, {}}
    };
    CHECK(saver.submit_snapshot(0, valid) == SubmitResult::accepted);
    saver.close();
    const auto file = dir.path / "step_0000.ckpt";
    rejects([&] { CheckpointLoader::load(file, {7, 2}); });
    rejects([&] { CheckpointLoader::load(file, {8, 1}); });
    auto result = CheckpointLoader::load(file, {8, 2});
    CHECK(result.tensors[0].name == longest && result.tensors[0].shape.size() == 8);
    CHECK(result.tensors[1].bytes.empty());
}
