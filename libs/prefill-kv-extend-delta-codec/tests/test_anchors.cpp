#include "support.hpp"

#include <numeric>
#include <utility>

int main() {
    using kvextend::Token;
    const std::array<Token, 7> ids{0x12345678u, 0, 0xffffffffu, 11, 55, 42, 0x80000000u};
    const kvextend::Prefix prefix(ids, {3, 1});
    const std::array<std::uint64_t, 3> hashes{
        0x333365f7329a930eull, 0xcb3a584f1f3e269cull, 0x5c623b2452978a0dull
    };
    CHECK(std::ranges::equal(prefix.block_hashes(), hashes));
    CHECK(prefix.checkpoints().size() == 2);
    CHECK(std::ranges::equal(prefix.checkpoints()[0], test::hex(
        "b977e8ba4baafde1377f53c1183f730a0886d24cf079c8bc1869457082541a5a")));
    CHECK(std::ranges::equal(prefix.checkpoints()[1], test::hex(
        "1a70c1050aaff1accbb6d9db4776065ba79a0fa5ad1fe6fa95533893374277b0")));
    CHECK(std::ranges::equal(prefix.digest(), test::hex(
        "19d9fbc88ce875fff91dd53b66000199ba7a8946b77db74627a4473cc823910e")));

    auto source = prefix;
    kvextend::Prefix destination(std::move(source));
    test::same_prefix(destination, prefix);
    test::same_prefix(source, kvextend::Prefix({}, prefix.layout()));
    source.extend(ids);
    test::same_prefix(source, prefix);
    destination = std::move(source);
    test::same_prefix(destination, prefix);
    source.extend(ids);
    test::same_prefix(source, prefix);

    std::array<Token, 257> tokens{};
    std::iota(tokens.begin(), tokens.end(), 123u);
    for (const kvextend::Layout layout : {kvextend::Layout{1, 1}, {3, 5}, {16, 4}, {127, 2}}) {
        kvextend::Prefix incremental({}, layout);
        for (std::size_t n = 0; n <= tokens.size(); ++n) {
            const auto request = std::span(tokens).first(n);
            const auto match = incremental.extend(request);
            CHECK(match.reused_tokens == (n == 0 ? 0 : n - 1));
            CHECK(match.delta_tokens.size() == (n == 0 ? 0 : 1));
            CHECK(incremental.block_hashes().size() ==
                  (n + layout.block_tokens - 1) / layout.block_tokens);
            CHECK(incremental.checkpoints().size() == n / layout.block_tokens / layout.checkpoint_blocks);
            test::same_prefix(incremental, kvextend::Prefix(request, layout));
        }
    }

    const kvextend::Prefix original(tokens, {8, 4});
    tokens[31] ^= 0x80000000u;
    const kvextend::Prefix edited(tokens, {8, 4});
    for (std::size_t i = 0; i < original.block_hashes().size(); ++i) {
        CHECK((original.block_hashes()[i] != edited.block_hashes()[i]) == (i == 3));
    }
    for (std::size_t i = 0; i < original.checkpoints().size(); ++i) {
        CHECK(original.checkpoints()[i] != edited.checkpoints()[i]);
    }
}
