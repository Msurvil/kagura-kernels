#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "ngram/decoder.hpp"
#include "ngram/reader.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using namespace ngram;

struct ScratchDirectory {
    fs::path root = fs::temp_directory_path() /
        ("ngram-files-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    ScratchDirectory() { check(fs::create_directory(root)); }
    ~ScratchDirectory() {
        std::error_code error;
        fs::remove_all(root, error);
    }
};

void write_file(const fs::path& path, std::span<const Byte> data) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    file.close();
    check(file.good());
}

bool direct_available(const fs::path& path) {
    try {
        DiskBlockFile probe(path, IoMode::direct);
    } catch (const std::system_error& error) {
        const auto code = error.code();
#ifdef _WIN32
        if (code.value() == ERROR_INVALID_FUNCTION || code.value() == ERROR_NOT_SUPPORTED ||
            code.value() == ERROR_INVALID_PARAMETER) {
#else
        if (code == std::errc::operation_not_supported || code == std::errc::invalid_argument) {
#endif
            std::puts("Direct opens unavailable on the test filesystem");
            return false;
        }
        throw;
    }
    return true;
}

int main() {
    ScratchDirectory scratch;
    const auto code_path = scratch.root / "codes.bin";
    const auto scale_path = scratch.root / "scales.bin";
    expect_error<std::system_error>([&] { DiskBlockFile missing(code_path); });

    TableData table(4201, 160);
    write_file(code_path, table.codes);
    write_file(scale_path, table.scales);
    CoalescedReadPlanner planner(table.layout, 6);
    const RowId ids[]{4200, 25, 0, 2000, 25, 819};
    const auto& plan = planner.plan(ids);
    std::vector<Byte> raw_codes(6 * 160), raw_scales(6 * 5);
    std::vector<float> decoded(6 * 160);
    for (auto mode : {IoMode::buffered, IoMode::direct}) {
        if (mode == IoMode::direct && !direct_available(code_path)) {
            continue;
        }
        DiskBlockFile codes(code_path, mode), scales(scale_path, mode);
        TableIoReader reader(table.layout, {codes}, {scales}, 6, plan.max_extent_bytes());
        reader.read_raw(plan, raw_codes, raw_scales);
        reader.read_decoded(plan, decoded);
        for (std::size_t i = 0; i < std::size(ids); ++i) {
            for (std::size_t j = 0; j < 160; ++j) {
                const Byte code = table.codes[ids[i] * 160 + j];
                const Byte scale = table.scales[ids[i] * 5 + j / 32];
                check(raw_codes[i * 160 + j] == code);
                check(raw_scales[i * 5 + j / 32] == scale);
                check(std::bit_cast<std::uint32_t>(decoded[i * 160 + j]) ==
                      std::bit_cast<std::uint32_t>(decode_value(code, scale)));
            }
        }
    }

    // A single nonzero padding byte or a single missing byte invalidates the pair.
    table.codes.back() = 1;
    write_file(code_path, table.codes);
    auto open_pair = [&] {
        DiskBlockFile codes(code_path), scales(scale_path);
        TableIoReader reader(table.layout, {codes}, {scales}, 6, plan.max_extent_bytes());
    };
    expect_error<std::runtime_error>(open_pair);
    fs::resize_file(code_path, table.codes.size() - 1);
    expect_error<std::runtime_error>(open_pair);
    table.codes.back() = 0;
    write_file(code_path, table.codes);
    fs::resize_file(scale_path, table.scales.size() - 4096);
    expect_error<std::runtime_error>(open_pair);
#ifndef _WIN32
    // A POSIX writer may truncate an already open file, bypassing the size check.
    write_file(scale_path, table.scales);
    DiskBlockFile codes(code_path), scales(scale_path);
    TableIoReader reader(table.layout, {codes}, {scales}, 6, plan.max_extent_bytes());
    fs::resize_file(code_path, 4096);
    expect_error<std::runtime_error>([&] { reader.read_decoded(plan, decoded); });
#endif
}
