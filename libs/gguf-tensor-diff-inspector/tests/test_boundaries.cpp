#include "support.hpp"

int main() {
    const auto gg = fx::gguf({{"a", 0, {1}, fx::floats({1})}, {"b", 0, {1}, fx::floats({2})}});
    const auto st = fx::safe({{"a", "U8", {5}, fx::Bytes(5)}});
    for (const auto* model : {&gg, &st}) {
        for (std::size_t n = 0; n < model->size(); ++n) {
            const fx::Bytes prefix(model->begin(), model->begin() + n);
            CHECK(fx::invalid(prefix));
        }
    }
    auto broken = gg;
    broken[24 + 33 + 25] = 0;
    CHECK(fx::invalid(broken));
    broken[24 + 33 + 25] = 1;
    CHECK(fx::invalid(broken));
    broken = gg;
    for (int i = 0; i < 8; ++i) broken[8 + i] = 255;
    CHECK(fx::invalid(broken));
    CHECK(fx::invalid(fx::gguf({{"x", 0, {1ull << 63, 8}, {}}})));
    CHECK(fx::invalid(fx::safe({{"x", "F64", {1ull << 62}, {}}})));
    CHECK(fx::invalid(fx::safe({{"x", "U8", std::vector<fx::u64>(65, 1), {1}}})));
    CHECK(fx::invalid(fx::json("{}", {0})));
    CHECK(fx::invalid(fx::Bytes(8, 255)));
    constexpr auto overflow = R"({"a":{"dtype":"U8","shape":[18446744073709551616],"data_offsets":[0,0]}})";
    constexpr auto gap = R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})";
    constexpr auto overlap = R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},
                                "b":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})";
    CHECK(fx::invalid(fx::json(overflow)));
    CHECK(fx::invalid(fx::json(gap, {0, 1})));
    CHECK(fx::invalid(fx::json(overlap, {0, 1})));

    fx::Temp temp;
    ggdiff::Archive file(fx::write(temp.file("file"), st));
    fx::Bytes dest(6);
    CHECK(fx::rejected([&] { file.read_at(st.size() - 5, dest); }));
    CHECK(fx::rejected([&] { file.read_at(~fx::u64{0}, dest); }));
    auto wrong = file.tensors()[0];
    wrong.shape = {6};
    CHECK(fx::rejected([&] { ggdiff::compare_tensor(file, wrong, file, file.tensors()[0]); }));

#ifdef __linux__
    // Only the last page of this sparse payload needs physical space.
    constexpr auto header = R"({"huge":{"dtype":"U8","shape":[4294967296],"data_offsets":[0,4294967296]},
                               "tail":{"dtype":"U8","shape":[1],"data_offsets":[4294967296,4294967297]}})";
    const auto prefix = fx::json(header);
    const auto path = fx::write(temp.file("sparse"), prefix);
    std::filesystem::resize_file(path, prefix.size() + (1ull << 32));
    std::ofstream(path, std::ios::binary | std::ios::app).put(42);
    ggdiff::Archive large(path);
    const auto result = ggdiff::compare(large, large, {{129, 0}, {}});
    CHECK(result.passed() && result.tensors[0].metrics->samples == 129);
    CHECK(result.tensors[0].metrics->bytes_read == 516);
    CHECK(large.tensors()[1].offset > (1ull << 32));
    large.read_at(large.tensors()[1].offset, std::span(dest).first(1));
    CHECK(dest[0] == 42);
#endif
}
