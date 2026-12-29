#include "support.hpp"

#include <string_view>

namespace {

// Independent bit-at-a-time checksum for constructing malformed but CRC-valid data.
std::uint32_t crc(std::string_view text) {
    std::uint32_t x = UINT32_MAX;
    for (unsigned char c : text) {
        x ^= c;
        for (int j = 0; j < 8; ++j) x = (x >> 1) ^ ((x & 1) ? 0x82f63b78u : 0u);
    }
    return ~x;
}

void set32(std::string& file, std::size_t pos, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) file.at(pos + i) = static_cast<char>((v >> (i * 8)) & 255);
}

void checksum(std::string& file, std::size_t start, std::size_t end) {
    set32(file, end - 4, crc(std::string_view(file).substr(start, end - start - 4)));
}

void bad_archive(const std::string& file) {
    test::throws<tk64::ArchiveError>([&] { tk64::Top64Reader reader(test::bytes(file)); });
}

void bad_chunk(std::string file, std::size_t pos, unsigned value, bool decode = true) {
    file.at(pos) = static_cast<char>(value);
    checksum(file, 16, file.size() - 32);
    if (decode) {
        tk64::Top64Reader reader(test::bytes(file));
        test::throws<tk64::ArchiveError>([&] { (void)reader.read(0); });
    } else bad_archive(file);
}

} // namespace

int main() {
    CHECK(crc("123456789") == 0xe3069283);
    std::array<float, tk64::k> flat{};
    const auto sample = tk64::extract_top64(flat);
    const auto file = test::encode({&sample, 1});
    for (std::size_t n = 0; n < file.size(); ++n) bad_archive(file.substr(0, n));
    bad_archive(file + ' ');
    for (std::size_t pos = 0; pos < file.size(); ++pos) {
        auto copy = file;
        copy[pos] ^= 1;
        bad_archive(copy);
    }
    for (std::size_t offset : {0, 4, 6, 8}) {
        auto copy = file;
        copy[offset]++;
        checksum(copy, 0, 16);
        bad_archive(copy);
    }
    for (std::size_t offset : {32, 24, 16, 8}) {
        auto copy = file;
        set32(copy, copy.size() - offset, UINT32_MAX);
        checksum(copy, copy.size() - 32, copy.size());
        bad_archive(copy);
    }
    bad_chunk(file, 16, 1, false);
    bad_chunk(file, 18, 255, false);
    constexpr std::size_t record = 20;
    bad_chunk(file, record + 24, 0);
    bad_chunk(file, record + 24, 33);
    bad_chunk(file, record + 24, 32);
    bad_chunk(file, record + 25, 0);
    bad_chunk(file, record + 23, 0x7f);
    bad_chunk(file, record + 41, 128);
    bad_chunk(file, record + 103, 128);
    auto copy = file;
    copy[record + 41] = copy[record + 42] = static_cast<char>(255);
    bad_chunk(copy, record + 43, 4);
    copy = file;
    copy[record + 101] = copy[record + 102] = static_cast<char>(255);
    bad_chunk(copy, record + 103, 3);
    // Exercise the decoder across many damaged fields after passing CRC.
    // Some edits just produce another valid distribution.
    test::Random random;
    for (int trial = 0; trial < 2000; ++trial) {
        copy = file;
        for (int i = 0; i < 4; ++i)
            copy[record + random.next() % 104] = static_cast<char>(random.next() & 255);
        checksum(copy, 16, copy.size() - 32);
        tk64::Top64Reader reader(test::bytes(copy));
        try {
            const auto value = reader.read(0);
            CHECK(std::isfinite(value.logsumexp));
            CHECK(std::isfinite(value.probabilities()[0]));
        } catch (const tk64::ArchiveError&) {
            continue;
        }
    }
    // A valid first chunk cannot conceal a checksum failure in a later chunk.
    std::vector<tk64::Top64> many(129, sample);
    copy = test::encode(many);
    copy[copy.size() - 64] ^= 1;
    bad_archive(copy);
}
