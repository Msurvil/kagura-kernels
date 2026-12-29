#include "support.hpp"

int main() {
    constexpr unsigned n = 100003;
    fx::Bytes ramp;
    for (unsigned i = 0; i < n; ++i)
        fx::put(ramp, std::bit_cast<std::uint32_t>(static_cast<float>(i)), 4);
    fx::Temp dir;
    ggdiff::Archive a(fx::write(dir.file("a"), fx::safe({{"ramp", "F32", {n}, ramp}})));
    ggdiff::Archive b(fx::write(dir.file("b"), fx::gguf({{"ramp", 0, {n}, fx::Bytes(4 * n)}})));
    const auto& x = a.tensors()[0];
    const auto& y = b.tensors()[0];
    const auto m = ggdiff::compare_tensor(a, x, b, y, {777, 123});
    CHECK(m.samples == 777 && m.bytes_read == 777 * 16);
    CHECK(m.max_abs_err == 94035 && fx::near(m.rmse, std::sqrt(2441610675344. / 777.)));
    const auto repeat = ggdiff::compare_tensor(a, x, b, y, {777, 123});
    CHECK(m.rmse == repeat.rmse && m.max_abs_err == repeat.max_abs_err);
    CHECK(m.rmse == ggdiff::compare_tensor(b, y, a, x, {777, 123}).rmse);
    CHECK(m.rmse != ggdiff::compare_tensor(a, x, b, y, {777, 124}).rmse);
    CHECK(fx::rejected([&] { ggdiff::compare_tensor(a, x, b, y, {0, 1}); }));
    for (unsigned k : {1u, 2u, 127u, 128u, 129u, 255u, 256u, n - 1, n, n + 1}) {
        const auto same = ggdiff::compare_tensor(a, x, a, x, {k, 42});
        CHECK(same.samples == (k > n ? n : k));
        CHECK(same.rmse == 0 && same.cosine == 1 && same.max_abs_err == 0);
        CHECK(std::isinf(same.sqnr_db) && same.sqnr_db > 0);
        CHECK(same.bytes_read <= 16 * k);
    }
    const auto all = ggdiff::compare_tensor(a, x, b, y, {n, 0});
    CHECK(fx::near(all.rmse, std::sqrt((n - 1.) * (2. * n - 1.) / 6.)));

    fx::Bytes packed, ref;
    for (int block = 0; block < 515; ++block) {
        fx::put(packed, 0x3c00, 2);
        for (int i = 0; i < 32; ++i) {
            const int q = (block + i) % 255 - 127;
            packed.push_back(static_cast<std::uint8_t>(q));
            fx::append(ref, fx::repeated(static_cast<float>(q), 1, true));
        }
    }
    auto left = fx::safe({{"q", "BF16", {515, 32}, ref}});
    auto right = fx::gguf({{"q", 8, {515, 32}, packed}});
    for (unsigned limit : {1, 7, 123, 512, 4096, 16479, 16480}) {
        const auto result = fx::metrics(left, right, {limit, 19});
        CHECK(result.samples == limit && result.rmse == 0);
        if (limit == 16480) CHECK(result.bytes_read == ref.size() + packed.size());
    }

    std::vector<fx::Safe> entries;
    for (int i = 0; i < 8; ++i)
        entries.push_back({"layer." + std::to_string(i), "F32", {513}, fx::repeated(1, 513)});
    const auto clean = fx::safe(entries);
    entries[5].data.back() ^= 0x80; // Only the sign bit of the final element.
    const auto corrupt = fx::diff(clean, fx::safe(entries));
    CHECK(corrupt.top.size() == 1 && corrupt.top[0] == 5);
    const auto& bad = corrupt.tensors[5];
    CHECK(bad.name() == "layer.5" && bad.metrics->max_abs_err == 2);
    CHECK(fx::near(bad.metrics->rmse, 2 / std::sqrt(513.)));
    for (std::size_t i = 0; i < 8; ++i)
        if (i != 5) CHECK(corrupt.tensors[i].metrics->rmse == 0);
}
