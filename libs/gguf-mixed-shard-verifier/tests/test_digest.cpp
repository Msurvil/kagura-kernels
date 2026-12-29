#include "test.hpp"

#include <algorithm>

namespace test {

std::uint32_t serial_crc(std::string_view input) {
    std::uint32_t crc = 0xffffffffu;
    for (unsigned char c : input) {
        crc ^= c;
        for (int i = 0; i < 8; ++i) {
            const bool low = (crc & 1) != 0;
            crc >>= 1;
            if (low) {
                crc ^= 0x82f63b78u;
            }
        }
    }
    return ~crc;
}

gsv::Digest digest(std::string_view text, std::size_t step) {
    gsv::Hasher h;
    while (!text.empty()) {
        const auto chunk = text.substr(0, step);
        h.update(std::as_bytes(std::span(chunk)));
        h.update({});
        text.remove_prefix(chunk.size());
    }
    const auto result = h.finish();
    CHECK(h.finish() == result);
    return result;
}

void cases() {
    CHECK(gsv::hex_crc32c(test::digest("", 1)) == "00000000");
    CHECK(gsv::hex_crc32c(test::digest("123456789", 9)) == "e3069283");
    CHECK(gsv::hex_sha256(test::digest("", 1)) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(gsv::hex_sha256(test::digest("abc", 1)) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    struct Vector { std::size_t size; const char* sha; };
    constexpr Vector cases[]{
        {55, "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"},
        {56, "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"},
        {63, "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"},
        {64, "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"},
        {65, "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0"},
        {119, "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb"},
        {120, "2f3d335432c70b580af0e8e1b3674a7c020d683aa5f73aaaedfdc55af904c21c"},
        {1000000, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"}
    };
    for (const auto& v : cases) {
        const std::string bytes(v.size, 'a');
        const auto result = test::digest(bytes, 127);
        CHECK(gsv::hex_sha256(result) == v.sha);
        CHECK(result.crc32c == test::serial_crc(bytes));
    }
    std::string bytes;
    for (unsigned i = 0; i < 8193; ++i) {
        bytes.push_back(static_cast<char>((37 * i + (i >> 3)) & 255));
    }
    const auto reference = test::digest(bytes, bytes.size());
    CHECK(reference.crc32c == test::serial_crc(bytes));
    for (std::size_t step = 1; step <= 130; ++step) {
        CHECK(test::digest(bytes, step) == reference);
    }
}

} // namespace test

int main() { return test::run(test::cases); }
