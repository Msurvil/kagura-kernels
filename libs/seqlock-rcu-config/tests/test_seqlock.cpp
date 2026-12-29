// SPDX-License-Identifier: MIT
#include <seqlock_rcu/seqlock.hpp>

#include "check.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <type_traits>

using seqlock_rcu::SeqLock;

template <class T>
concept CanStore = requires { typename SeqLock<T>; };

struct NoDefault {
    explicit NoDefault(int n) : value(n) {}
    NoDefault& operator=(const NoDefault&) = delete;
    int value;
};

struct Padded {
    std::uint8_t tag;
    std::uint64_t generation;
};

static_assert(!CanStore<std::string>);
static_assert(CanStore<NoDefault>);
static_assert(!std::is_default_constructible_v<SeqLock<NoDefault>>);
static_assert(!std::is_copy_constructible_v<SeqLock<int>>);

int main() {
    SeqLock<std::uint64_t> scalar;
    CHECK(scalar.read() == 0);
    scalar.write(42);
    std::uint64_t value{};
    CHECK(scalar.try_read(value));
    CHECK(value == 42);

    SeqLock<bool> flag(true);
    CHECK(flag.read());
    flag.write(false);
    CHECK(!flag.read());

    using OddSize = std::array<unsigned char, 13>;
    const OddSize initial{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    SeqLock<OddSize> bytes(initial);
    CHECK(bytes.read() == initial);
    OddSize replacement{};
    replacement.fill(0xa5);
    bytes.write(replacement);
    OddSize copy{};
    CHECK(bytes.try_read(copy));
    CHECK(copy == replacement);

    std::array<unsigned char, 257> large{};
    SeqLock<decltype(large)> many_words(large);
    large.fill(0xc3);
    many_words.write(large);
    CHECK(many_words.read() == large);

    SeqLock<Padded> padded({1, 2});
    padded.write({3, 4});
    const auto record = padded.read();
    CHECK(record.tag == 3 && record.generation == 4);

    SeqLock<NoDefault> special(NoDefault{7});
    CHECK(special.read().value == 7);
    special.write(NoDefault{11});
    NoDefault output{0};
    CHECK(special.try_read(output));
    CHECK(output.value == 11);
}
