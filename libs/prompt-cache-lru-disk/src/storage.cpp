// SPDX-License-Identifier: MIT
#include "storage.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <string>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace prompt_cache::storage {
namespace {

using Bytes = std::span<const std::byte>;
using Header = std::array<std::byte, DiskCache::header_bytes>;
constexpr std::uint32_t magic = 0x564b4350; // PCKV, little endian
constexpr std::uint32_t version = 1;

struct CrcTables {
    std::uint32_t row[8][256]{};

    constexpr CrcTables() {
        for (std::uint32_t i = 0; i < 256; ++i) {
            auto c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c >> 1) ^ ((c & 1) ? 0xedb88320u : 0u);
            }
            row[0][i] = c;
        }
        // Each successive row advances the remainder by one more zero byte.
        for (int k = 1; k < 8; ++k) {
            for (unsigned i = 0; i < 256; ++i) {
                const auto c = row[k - 1][i];
                row[k][i] = (c >> 8) ^ row[0][c & 255u];
            }
        }
    }
};
constexpr CrcTables crc_tables;

// CRC-32/ISO-HDLC. Pass a completed CRC back in to continue a stream.
std::uint32_t crc32(Bytes data, std::uint32_t previous = 0) {
    const auto& t = crc_tables.row;
    auto c = ~previous;
    // Slicing by eight, with byte loads for unaligned and big-endian hosts.
    while (data.size() >= 8) {
        const auto b = [&](std::size_t i) { return std::to_integer<unsigned>(data[i]); };
        c = t[7][(c & 255u) ^ b(0)] ^ t[6][((c >> 8) & 255u) ^ b(1)] ^
            t[5][((c >> 16) & 255u) ^ b(2)] ^ t[4][(c >> 24) ^ b(3)] ^
            t[3][b(4)] ^ t[2][b(5)] ^ t[1][b(6)] ^ t[0][b(7)];
        data = data.subspan(8);
    }
    for (auto b : data) {
        c = (c >> 8) ^ t[0][(c ^ std::to_integer<unsigned>(b)) & 255u];
    }
    return ~c;
}

template<class UInt>
void encode(Header& h, std::size_t offset, UInt value) {
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        h[offset + i] = static_cast<std::byte>(value & 255u);
        value >>= 8;
    }
}

template<class UInt>
UInt decode(const Header& h, std::size_t offset) {
    UInt value = 0;
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        value |= std::to_integer<UInt>(h[offset + i]) << (8 * i);
    }
    return value;
}

Header make_header(Id id, Bytes payload) {
    Header h{};
    encode(h, 0, magic);
    encode(h, 4, version);
    encode(h, 8, id.key.lo);
    encode(h, 16, id.key.hi);
    encode(h, 24, id.model);
    encode<std::uint64_t>(h, 32, payload.size());
    encode(h, 40, crc32(payload));
    encode(h, 44, crc32(Bytes{h}.first<44>()));
    return h;
}

std::string hex64(std::uint64_t value) {
    std::string result(16, '0');
    for (auto i = result.size(); i != 0; --i) {
        result[i - 1] = "0123456789abcdef"[value & 15u];
        value >>= 4;
    }
    return result;
}

bool parse_hex(const fs::path::string_type& s, std::size_t offset, std::uint64_t& value) {
    value = 0;
    for (std::size_t i = offset; i < offset + 16; ++i) {
        const auto c = s[i];
        unsigned digit;
        if (c >= '0' && c <= '9') {
            digit = static_cast<unsigned>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            digit = static_cast<unsigned>(c - 'a' + 10);
        } else {
            return false;
        }
        value = (value << 4) | digit;
    }
    return true;
}

#ifdef _WIN32
using Handle = HANDLE;

bool write_all(Handle file, Bytes remaining) {
    while (!remaining.empty()) {
        const auto n = static_cast<DWORD>(std::min<std::size_t>(remaining.size(), 1u << 30));
        DWORD written;
        if (!WriteFile(file, remaining.data(), n, &written, nullptr) || !written) {
            return false;
        }
        remaining = remaining.subspan(written);
    }
    return true;
}
#else
using Handle = int;

bool write_all(Handle file, Bytes remaining) {
    while (!remaining.empty()) {
        const auto n = std::min<std::size_t>(remaining.size(), 1u << 30);
        const auto written = ::write(file, remaining.data(), n);
        if (written < 0 && errno == EINTR) {
            continue;
        }
        if (written <= 0) {
            return false;
        }
        remaining = remaining.subspan(static_cast<std::size_t>(written));
    }
    return true;
}

bool sync_file(Handle file) {
    int result;
    do {
        result = ::fsync(file);
    } while (result != 0 && errno == EINTR);
    return result == 0;
}
#endif

} // namespace

fs::path filename(Id id) {
    return "pc-" + hex64(id.model) + "-" + hex64(id.key.hi) + hex64(id.key.lo) + ".kv";
}

Kind parse_name(const fs::path& basename, Id& id) {
    const auto& s = basename.native();
    const bool temp = s.size() == 59 && s.ends_with(fs::path(".tmp").native());
    if ((!temp && s.size() != 55) || !s.starts_with(fs::path("pc-").native()) ||
        s[19] != '-' || s.compare(52, 3, fs::path(".kv").native()) != 0 ||
        !parse_hex(s, 3, id.model) || !parse_hex(s, 20, id.key.hi) ||
        !parse_hex(s, 36, id.key.lo)) {
        return Kind::other;
    }
    return temp ? Kind::temporary : Kind::entry;
}

ErrorCode read(const fs::path& path, Id id, std::uint64_t& bytes,
               std::vector<std::byte>* out) {
    std::error_code ec;
    const auto status = fs::symlink_status(path, ec);
    if (status.type() == fs::file_type::not_found) {
        return ErrorCode::miss;
    }
    if (ec || !fs::is_regular_file(status)) {
        return ErrorCode::io_error;
    }
    const auto length = fs::file_size(path, ec);
    if (ec) {
        return ErrorCode::io_error;
    }
    if (length < DiskCache::header_bytes || (out && length != bytes)) {
        return ErrorCode::corrupt;
    }

    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return ErrorCode::io_error;
    }
    Header h;
    if (!stream.read(reinterpret_cast<char*>(h.data()), h.size())) {
        return stream.bad() ? ErrorCode::io_error : ErrorCode::corrupt;
    }
    const auto payload_size = decode<std::uint64_t>(h, 32);
    if (decode<std::uint32_t>(h, 44) != crc32(Bytes{h}.first<44>()) ||
        decode<std::uint32_t>(h, 0) != magic || decode<std::uint32_t>(h, 4) != version ||
        decode<std::uint64_t>(h, 8) != id.key.lo || decode<std::uint64_t>(h, 16) != id.key.hi ||
        payload_size != length - h.size()) {
        return ErrorCode::corrupt;
    }
    if (decode<std::uint64_t>(h, 24) != id.model) {
        return ErrorCode::model_mismatch;
    }

    if (out) {
        if (payload_size > out->max_size()) {
            return ErrorCode::too_large;
        }
        out->resize(static_cast<std::size_t>(payload_size));
    }
    std::array<std::byte, 64 * 1024> scratch;
    std::uint32_t crc = 0;
    for (std::uint64_t offset = 0; offset < payload_size;) {
        const auto n = static_cast<std::size_t>(
            std::min<std::uint64_t>(scratch.size(), payload_size - offset));
        auto* dst = out ? out->data() + static_cast<std::size_t>(offset) : scratch.data();
        if (!stream.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n))) {
            return stream.bad() ? ErrorCode::io_error : ErrorCode::corrupt;
        }
        crc = crc32({dst, n}, crc);
        offset += n;
    }
    if (crc != decode<std::uint32_t>(h, 40)) {
        return ErrorCode::corrupt;
    }
    bytes = length;
    return ErrorCode::ok;
}

bool commit(const fs::path& path, const fs::path& temp, Id id,
            Bytes payload, fs::file_time_type stamp) noexcept {
    const auto header = make_header(id, payload);
    std::error_code ec;
#ifdef _WIN32
    const Handle file = CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        return false;
    }
    bool ok = write_all(file, header) && write_all(file, payload) && FlushFileBuffers(file);
    ok = CloseHandle(file) && ok;
    if (ok) {
        fs::last_write_time(temp, stamp, ec);
        ok = !ec && MoveFileExW(temp.c_str(), path.c_str(),
                                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
    }
#else
    const Handle file = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (file < 0) {
        return false;
    }
    bool ok = write_all(file, header) && write_all(file, payload);
    if (ok) {
        fs::last_write_time(temp, stamp, ec);
        ok = !ec && sync_file(file);
    }
    ok = ::close(file) == 0 && ok;
    ok = ok && ::rename(temp.c_str(), path.c_str()) == 0;
#endif
    if (!ok) {
        fs::remove(temp, ec);
    }
    return ok;
}

bool sync_directory(const fs::path& directory) {
#ifdef _WIN32
    // The replace itself uses MOVEFILE_WRITE_THROUGH.
    (void)directory;
    return true;
#else
    const int fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    const bool ok = sync_file(fd);
    return ::close(fd) == 0 && ok;
#endif
}

} // namespace prompt_cache::storage
