#include "ngram/reader.hpp"
#include "test_support.hpp"

#include <array>
#include <stdexcept>

using namespace ngram;

std::vector<std::uint32_t> checksums(std::span<const Byte> data) {
    std::vector<std::uint32_t> result;
    while (!data.empty()) {
        result.push_back(crc32(data.first(4096)));
        data = data.subspan(4096);
    }
    return result;
}

int main() {
    const Byte sample[]{'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    check(crc32(sample) == 0xcbf43926u);
    TableData table(100, 4096);
    MemoryBlockFile codes(table.codes), scales(table.scales);
    const auto code_crc = checksums(table.codes);
    const auto scale_crc = checksums(table.scales);
    const Byte sentinel = table.scales.back();
    table.scales.back() = 1;
    expect_error<std::runtime_error>([&] {
        TableIoReader reader(table.layout, {codes}, {scales}, 2, 4096);
    });
    table.scales.back() = sentinel;
    expect_error<std::invalid_argument>([&] {
        TableIoReader reader(table.layout, {codes, scale_crc}, {scales}, 2, 4096);
    });
    expect_error<std::invalid_argument>([&] {
        TableIoReader reader(table.layout, {codes}, {scales}, 2, 4097);
    });
    expect_error<std::length_error>([&] {
        TableIoReader reader(table.layout, {codes}, {scales}, SIZE_MAX, 4096);
    });
    MemoryBlockFile truncated(std::span(table.scales).first(table.scales.size() - 1));
    expect_error<std::runtime_error>([&] {
        TableIoReader reader(table.layout, {codes}, {truncated}, 2, 4096);
    });
    expect_error<std::runtime_error>([&] {
        TableIoReader reader({99, 4096}, {codes}, {scales}, 2, 4096);
    });

    TableIoReader reader(table.layout, {codes, code_crc}, {scales, scale_crc}, 2, 12288);
    CoalescedReadPlanner planner(table.layout, 2);
    const RowId ids[]{64, 66};
    const auto& plan = planner.plan(ids, 4096);
    std::vector<float> output(8192);
    reader.read_decoded(plan, output);
    // Corruption inside a gap is checked too since the entire extent was read.
    table.codes[65 * 4096 + 817] ^= 1;
    expect_error<std::runtime_error>([&] { reader.read_decoded(plan, output); });
    table.codes[65 * 4096 + 817] ^= 1;
    table.scales[64 * 128] ^= 1;
    expect_error<std::runtime_error>([&] { reader.read_decoded(plan, output); });
    table.scales[64 * 128] ^= 1;
    reader.read_decoded(plan, output);

    alignas(4096) std::array<Byte, 8192> buffer{};
    expect_error<std::invalid_argument>([&] { codes.read(1, buffer); });
    expect_error<std::invalid_argument>([&] { codes.read(0, {}); });
    expect_error<std::invalid_argument>([&] { codes.read(0, std::span(buffer).first(4095)); });
    expect_error<std::invalid_argument>([&] {
        codes.read(0, std::span(buffer).subspan(1, 4096));
    });
    expect_error<std::out_of_range>([&] { codes.read(codes.size_bytes() - 4096, buffer); });
    expect_error<std::out_of_range>([&] { codes.read(UINT64_MAX - 4095, buffer); });
}
