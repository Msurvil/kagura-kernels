#include "support.hpp"

using namespace test;

int main() {
    TempDir dir;
    std::string name = "model.layer.0";
    std::array<std::uint64_t, 2> dims{2, 4};
    std::array<std::uint32_t, 8> model{
        0, 0x80000000u, 1, 0x7f800000u, 0xff800000u, 0x7fc00019u, 0x3f800000u, 0xbf800000u
    };
    std::uint16_t adapter = 0x7fc1;
    std::array<std::uint64_t, 1> optimizer_shape{16385};
    std::vector<std::uint64_t> optimizer(optimizer_shape[0]);
    for (std::size_t i = 0; i < optimizer.size(); ++i)
        optimizer[i] = 0x1bb9dc7ea13958e1ull * (i + 1);
    const std::uint64_t empty_dims[]{17, 0, 16};
    const TensorView tensors[]{
        {name, DType::f32, dims, std::as_bytes(std::span(model))},
        {"adapter", DType::bf16, {}, std::as_bytes(std::span(&adapter, 1))},
        {"optimizer.m", DType::f64, optimizer_shape, std::as_bytes(std::span(optimizer))},
        {"optimizer.v", DType::f16, empty_dims, {}}
    };

    std::vector<Tensor> original;
    for (const auto& t : tensors)
        original.push_back({std::string(t.name), t.dtype, {t.shape.begin(), t.shape.end()},
                            {t.bytes.begin(), t.bytes.end()}});
    constexpr auto loss_bits = 0xfff8000000000005ull;
    constexpr Metadata metadata{UINT64_MAX, 9007199254740993ull, std::bit_cast<double>(loss_bits)};
    AsyncCheckpointSaver saver({dir.path, 32 + 2 + optimizer.size() * 8, 4});
    CHECK(saver.submit_snapshot(metadata, tensors) == SubmitResult::accepted);
    name[0] = 'z';
    dims.fill(0);
    model.fill(99);
    adapter = 0;
    optimizer.clear();
    optimizer.shrink_to_fit();
    saver.flush();
    auto restored = CheckpointLoader::load_latest(dir.path);
    CHECK(restored.metadata.step == metadata.step);
    CHECK(restored.metadata.epoch == metadata.epoch);
    CHECK(std::bit_cast<std::uint64_t>(restored.metadata.loss) == loss_bits);
    CHECK(restored.tensors.size() == original.size());
    std::vector<TensorView> views;
    for (std::size_t i = 0; i < original.size(); ++i) {
        const auto& result = restored.tensors[i];
        CHECK(result.name == original[i].name);
        CHECK(result.dtype == original[i].dtype);
        CHECK(result.shape == original[i].shape);
        CHECK(result.bytes == original[i].bytes);
        views.push_back({result.name, result.dtype, result.shape, result.bytes});
    }
    const auto file = dir.path / "step_18446744073709551615.ckpt";
    const auto first = read(file);
    CHECK(saver.submit_snapshot(metadata, views) == SubmitResult::accepted);
    saver.close();
    CHECK(read(file) == first);
}
