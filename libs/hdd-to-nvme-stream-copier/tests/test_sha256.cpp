#include "support.hpp"
#include "sha_blocks.hpp"

using namespace test;

void vector_check(std::string_view message, std::string_view expected) {
    Sha256 state;
    const auto bytes = std::as_bytes(std::span(message));
    state.update(bytes);
    CHECK(hex(state.digest()) == expected);
    CHECK(state.digest() == parse_digest(expected));
    CHECK(state.size() == message.size());
    Sha256 fragmented;
    for (const auto& b : bytes) {
        fragmented.update({&b, 1});
        fragmented.update({});
    }
    CHECK(state.digest() == fragmented.digest());
}

int main() {
    vector_check("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    vector_check("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    vector_check("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                 "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    vector_check("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmn"
                 "hijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
                 "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");
    vector_check(std::string(1000000, 'a'),
                 "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

    struct Vector { std::size_t count; const char* expected; };
    const Vector padding[] = {
        {55, "463eb28e72f82e0a96c0a4cc53690c571281131f672aa229e0d45ae59b598b59"},
        {56, "da2ae4d6b36748f2a318f23e7ab1dfdf45acdc9d049bd80e59de82a60895f562"},
        {63, "29af2686fd53374a36b0846694cc342177e428d1647515f078784d69cdb9e488"},
        {64, "fdeab9acf3710362bd2658cdc9a29e8f9c757fcf9811603a8c447cd1d9151108"},
        {65, "4bfd2c8b6f1eec7a2afeb48b934ee4b2694182027e6d0fc075074f2fabb31781"},
        {120,"f52b23db1fbb6ded89ef42a23ce0c8922c45f25c50b568a93bf1c075420bbb7c"}
    };
    std::array<std::byte, 120> data{};
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = std::byte(i);
    for (const auto& v : padding) {
        const auto input = std::span(data).first(v.count);
        for (std::size_t split = 0; split <= input.size(); ++split) {
            Sha256 state;
            state.update(input.first(split));
            CHECK(state.digest() == hash(input.first(split)));
            state.update(input.subspan(split));
            CHECK(hex(state.digest()) == v.expected);
        }
    }

    auto random = pattern(64 * 4096 + 1);
    detail::State portable{8, 7, 6, 5, 4, 3, 2, 1}, dispatched = portable;
    for (std::size_t n = 1; n <= 4096; n *= 2) {
        detail::scalar_blocks(portable, random.data() + 1, n);
        detail::compressor()(dispatched, random.data() + 1, n);
        CHECK(portable == dispatched);
    }
}
