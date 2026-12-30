#include "files.hpp"

#include <string_view>

namespace {

void refresh_crc(test::Bytes& bytes) {
    const auto crc = trs::crc32c(std::span(bytes).first(bytes.size() - 4));
    for (unsigned i = 0; i < 4; ++i) {
        bytes[bytes.size() - 4 + i] = static_cast<std::byte>((crc >> (8 * i)) & 255);
    }
}

} // namespace

int main() {
    const std::string_view reference = "123456789";
    CHECK(trs::crc32c(std::as_bytes(std::span(reference))) == 0xe3069283u);
    CHECK(trs::crc32c({}) == 0);
    const test::Directory dir("codec");
    const auto path = dir.root / "state";
    const trs::CheckpointManager manager(path);
    manager.save(test::sample_state());
    const auto original = test::read_bytes(path);
    CHECK(original.size() == 227);
    CHECK(original[0] == std::byte{'T'} && original[1] == std::byte{'R'});
    CHECK(original[2] == std::byte{'S'} && original[3] == std::byte{'1'});
    CHECK(original[4] == std::byte{227} && original[7] == std::byte{0});
    CHECK(original[8] == std::byte{0x11} && original[15] == std::byte{0x88});
    auto bytes = original;
    ::refresh_crc(bytes);
    CHECK(bytes == original);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] ^= std::byte{1};
        test::overwrite(path, bytes);
        test::throws<std::runtime_error>([&] { (void)manager.load(); });
        bytes[i] ^= std::byte{1};
    }
    // Correct CRC, but invalid magic, size, schedule, tail, window or boolean.
    for (auto index : {0, 4, 40, 81, 141, 142}) {
        bytes = original;
        bytes[index] = std::byte{0xff};
        ::refresh_crc(bytes);
        test::overwrite(path, bytes);
        test::throws<std::runtime_error>([&] { (void)manager.load(); });
    }
    bytes = original;
    bytes.push_back(std::byte{0});
    test::overwrite(path, bytes);
    test::throws<std::runtime_error>([&] { (void)manager.load(); });
}
