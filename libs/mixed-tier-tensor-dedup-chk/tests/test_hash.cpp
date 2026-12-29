#include "support.hpp"

using namespace test;

namespace {

void sha_vector(std::span<const std::byte> input, std::string_view expected) {
    Sha256 sha;
    sha.update(input);
    CHECK(hex(sha.digest()) == expected);
    Sha256 fragments;
    fragments.update({});
    for (auto b : input) {
        fragments.update(std::span(&b, 1));
    }
    CHECK(fragments.digest() == sha.digest());
}

void fast_vector(std::span<const std::byte> input, std::uint64_t expected) {
    Fast64 fast;
    fast.update(input);
    CHECK(fast.digest() == expected);
}

} // namespace

int main() {
    sha_vector({}, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    sha_vector(view("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    sha_vector(view("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
               "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    sha_vector(view("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmn"
                    "hijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
               "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");
    sha_vector(view(std::string(1'000'000, 'a')),
               "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    sha_vector(ramp(55), "463eb28e72f82e0a96c0a4cc53690c571281131f672aa229e0d45ae59b598b59");
    sha_vector(ramp(63), "29af2686fd53374a36b0846694cc342177e428d1647515f078784d69cdb9e488");
    sha_vector(ramp(64), "fdeab9acf3710362bd2658cdc9a29e8f9c757fcf9811603a8c447cd1d9151108");
    sha_vector(ramp(65), "4bfd2c8b6f1eec7a2afeb48b934ee4b2694182027e6d0fc075074f2fabb31781");

    fast_vector({}, 0xef46db3751d8e999ULL);
    fast_vector(view("a"), 0xd24ec4f1a98c6e5bULL);
    fast_vector(view("abc"), 0x44bc2cf5ad770999ULL);
    fast_vector(view("123456789"), 0x8cb841db40e6ae83ULL);
    fast_vector(view("The quick brown fox jumps over the lazy dog"), 0x0b242d361fda71bcULL);
    fast_vector(ramp(256), 0x1facbe8406cd904bULL);

    // Snapshot every possible split including unaligned block starts.
    const auto data = ramp(300);
    const auto input = std::span(data).subspan(3);
    Sha256 expected_sha;
    Fast64 expected_fast(1234);
    expected_sha.update(input);
    expected_fast.update(input);
    for (std::size_t i = 0; i <= input.size(); ++i) {
        Sha256 sha;
        Fast64 fast(1234);
        sha.update(input.first(i));
        fast.update(input.first(i));
        const auto prefix = sha.digest();
        const auto prefix64 = fast.digest();
        sha.update({});
        fast.update({});
        CHECK(prefix == sha.digest());
        CHECK(prefix64 == fast.digest());
        sha.update(input.subspan(i));
        fast.update(input.subspan(i));
        CHECK(sha.digest() == expected_sha.digest());
        CHECK(fast.digest() == expected_fast.digest());
    }
}
