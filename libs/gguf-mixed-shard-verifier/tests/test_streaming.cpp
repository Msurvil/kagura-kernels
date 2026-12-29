#include "test.hpp"

#include <sstream>

namespace test {

std::size_t allocation_count() noexcept;

gsv::Digest reference(std::string_view bytes) {
    gsv::Hasher h;
    h.update(std::as_bytes(std::span(bytes)));
    return h.finish();
}

void cases() {
    using gsv::Code;
    std::string data;
    for (unsigned i = 0; i < 5003; ++i) {
        data.push_back(static_cast<char>(i & 255));
    }
    gsv::Shard shard;
    shard.file_bytes = data.size();
    shard.data_offset = 96;
    shard.alignment = 32;
    shard.tensors = {{"a", {64}, 24, 0, 64}, {"b", {1}, 24, 64, 1},
                     {"c", {3999}, 24, 128, 3999}, {"d", {20}, 24, 4864, 20}};
    std::array<gsv::Digest, 4> output;
    std::array<std::byte, 8192> buffer;
    const auto expected = test::reference(data);
    for (unsigned step : {1u, 7u, 32u, 63u, 64u, 65u, 96u, 160u, 511u, 4096u, 8192u}) {
        std::istringstream in(data);
        const auto before = test::allocation_count();
        const auto result = gsv::hash_shard(in, shard, std::span(buffer).first(step), output);
        CHECK(test::allocation_count() == before);
        CHECK(result == expected);
        for (std::size_t i = 0; i < output.size(); ++i) {
            const auto& t = shard.tensors[i];
            const auto bytes = std::string_view(data).substr(
                static_cast<std::size_t>(shard.data_offset + t.offset), static_cast<std::size_t>(t.bytes));
            CHECK(output[i] == test::reference(bytes));
        }
    }

    std::istringstream in(data);
    test::rejects(Code::schema, [&] { (void)gsv::hash_shard(in, shard, {}, output); });
    test::rejects(Code::schema, [&] { (void)gsv::hash_shard(in, shard, buffer, {}); });
    std::istringstream short_input(data.substr(0, data.size() - 1));
    test::rejects(Code::truncated, [&] { (void)gsv::hash_shard(short_input, shard, buffer, output); });
    std::istringstream long_input(data + "!");
    test::rejects(Code::io, [&] { (void)gsv::hash_shard(long_input, shard, buffer, output); });
    shard.tensors[1].offset = 32;
    test::rejects(Code::overlap, [&] { (void)gsv::hash_shard(in, shard, buffer, output); });
    shard.tensors.clear();
    CHECK(gsv::hash_shard(in, shard, buffer, {}) == expected);
}

} // namespace test

int main() { return test::run(test::cases); }
