#include "test.hpp"

#include <limits>
#include <vector>

namespace {

using namespace vnni;
constexpr auto invalid_backend = static_cast<Backend>(99);

void dispatch() {
    CHECK(available(Backend::automatic));
    CHECK(available(Backend::scalar));
    CHECK(!available(invalid_backend));
    const auto best = best_backend();
    CHECK(best != Backend::automatic && available(best));
    CHECK(available(Backend::avx2) == (best != Backend::scalar));
    CHECK(available(Backend::avx_vnni) == (best == Backend::avx_vnni));
    const char* label = best == Backend::scalar ? "scalar" :
                        best == Backend::avx2 ? "avx2" : "avx_vnni";
    std::printf("automatic backend = %s\n", label);

    std::vector<float> x(6 * hidden_size, 1.0f);
    std::vector<float> out(hidden_size, -1.0f);
    std::array<float, 6> weights{1, 1, 1, 1, 1, 1};
    std::array<std::uint16_t, 8> bits{};
    std::array<float, 8> values{};
    values.fill(1.0f);
    for (auto b : {invalid_backend, Backend::avx2, Backend::avx_vnni}) {
        if (available(b)) continue;
        CHECK(f32_to_bf16(values, bits, b) == Status::unsupported_backend);
        CHECK(fp16_to_f32(bits, values, b) == Status::unsupported_backend);
        CHECK(accumulate_f32({1, 6}, x, weights, out, b) == Status::unsupported_backend);
        for (auto v : bits) CHECK(v == 0);
        for (auto v : values) CHECK(v == 1.0f);
        for (auto v : out) CHECK(v == -1.0f);
    }
    CHECK(accumulate_f32({1, 6}, x, weights, out) == Status::ok);
    for (auto v : out) CHECK(v == 5.0f);
}

void invalid_arguments() {
    constexpr auto huge = std::numeric_limits<std::size_t>::max();
    std::array<float, 6> weights{1, 2, 3, 4, 5, 6};
    std::array<std::uint16_t, 7> bits{};
    CHECK(f32_to_bf16(weights, bits) == Status::size_mismatch);
    CHECK(fp16_to_f32(bits, weights) == Status::size_mismatch);
    CHECK(bits[0] == 0 && weights[0] == 1.0f);

    std::vector<std::uint16_t> e(6 * hidden_size, 1);
    std::vector<float> out(hidden_size, 19.0f);
    for (const auto shape : {Shape{0, 6}, Shape{9, 8}, Shape{1, 0}, Shape{1, 5},
                             Shape{8, 9}, Shape{huge, 8}, Shape{1, huge}}) {
        CHECK(accumulate_bf16(shape, e, weights, out) == Status::invalid_shape);
    }
    constexpr Shape valid{1, 6};
    CHECK(accumulate_bf16(valid, std::span(e).subspan(1), weights, out) == Status::size_mismatch);
    CHECK(accumulate_fp16(valid, e, std::span(weights).first(5), out) == Status::size_mismatch);
    CHECK(accumulate_fp16(valid, e, weights, std::span(out).subspan(1)) == Status::size_mismatch);
    CHECK(accumulate_bf16(valid, e, std::span(out).last(6), out) == Status::overlap);
    for (auto v : out) CHECK(v == 19.0f);

    std::vector<float> storage(7 * hidden_size, 2.0f);
    const auto x = std::span(storage).first(6 * hidden_size);
    const auto tail = std::span(storage).last(hidden_size);
    const auto partial = std::span(storage).subspan(6 * hidden_size - 1, hidden_size);
    CHECK(accumulate_f32(valid, x, weights, partial) == Status::overlap);
    CHECK(accumulate_f32(valid, x, weights, x.first(hidden_size)) == Status::overlap);
    for (auto v : storage) CHECK(v == 2.0f);
    CHECK(accumulate_f32(valid, x, weights, tail) == Status::ok);
    for (auto v : tail) CHECK(v == 44.0f);
}

} // namespace

int main(int argc, char** argv) {
    const auto name = test::name(argc, argv);
    if (name == "dispatch") dispatch();
    else if (name == "invalid_arguments") invalid_arguments();
    else return 2;
}
