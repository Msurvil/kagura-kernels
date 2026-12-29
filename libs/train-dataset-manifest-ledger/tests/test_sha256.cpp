#include "support.hpp"

#include <array>
#include <span>
#include <string_view>

using namespace tdml;
using test::check;

int main() {
    check(to_hex(sha256("abc")) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    check(to_hex(sha256(std::string(1'000'000, 'a'))) ==
          "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

    struct Vector { std::size_t length; std::string_view expected; };
    constexpr Vector cases[] = {
        {0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {1, "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d"},
        {55, "463eb28e72f82e0a96c0a4cc53690c571281131f672aa229e0d45ae59b598b59"},
        {56, "da2ae4d6b36748f2a318f23e7ab1dfdf45acdc9d049bd80e59de82a60895f562"},
        {63, "29af2686fd53374a36b0846694cc342177e428d1647515f078784d69cdb9e488"},
        {64, "fdeab9acf3710362bd2658cdc9a29e8f9c757fcf9811603a8c447cd1d9151108"},
        {65, "4bfd2c8b6f1eec7a2afeb48b934ee4b2694182027e6d0fc075074f2fabb31781"},
        {119, "da18797ed7c3a777f0847f429724a2d8cd5138e6ed2895c3fa1a6d39d18f7ec6"},
        {120, "f52b23db1fbb6ded89ef42a23ce0c8922c45f25c50b568a93bf1c075420bbb7c"},
        {128, "471fb943aa23c511f6f72f8d1652d9c880cfa392ad80503120547703e56a2be5"},
        {256, "40aff2e9d2d8922e47afd4648e6967497158785fbd1da870e7110266bf944880"},
        {1025, "b3981d93eeb64aa900f3e48cfcd48e9bbc89b77732c49ea201c93656c62b6a09"}};
    std::array<std::byte, 1026> data{};
    for (std::size_t i = 1; i < data.size(); ++i) data[i] = static_cast<std::byte>((i - 1) % 256);
    for (const auto& [length, hex] : cases) {
        const auto input = std::span{data}.subspan(1, length);
        const auto expected = digest_from_hex(hex);
        check(to_hex(expected) == hex);
        check(sha256(input) == expected);
        for (std::size_t split = 0; split <= length; ++split) {
            Sha256 hash;
            hash.update(input.first(split));
            check(hash.digest() == sha256(input.first(split)));
            hash.update(std::string_view{});
            hash.update(input.subspan(split));
            check(hash.digest() == expected);
            check(hash.digest() == expected);
        }
    }
    Sha256 hash;
    for (const char c : std::string_view("abc")) hash.update(std::string_view(&c, 1));
    check(hash.digest() == sha256("abc"));
    for (auto s : {std::string(63, '0'), std::string(65, '0'), std::string(64, 'A'),
                   std::string(64, 'g'), std::string(64, '\0')}) {
        test::rejects([&] { (void)digest_from_hex(s); });
    }
}
