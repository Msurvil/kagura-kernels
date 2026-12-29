#include "ngram/decoder.hpp"
#include "ngram/reader.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

using namespace ngram;

class CountingFile final : public BlockFile {
public:
    explicit CountingFile(std::span<const Byte> data) : file_(data) {}
    std::uint64_t size_bytes() const noexcept override { return file_.size_bytes(); }
    mutable std::vector<ByteRange> reads;

private:
    MemoryBlockFile file_;
    void read_blocks(std::uint64_t offset, std::span<Byte> buffer) const override {
        file_.read(offset, buffer);
        reads.push_back({offset, buffer.size()});
    }
};

// Materialize only the last sector, even for tables with 64-bit scale offsets.
class LastSectorFile final : public BlockFile {
public:
    LastSectorFile(std::uint64_t offset, std::size_t width, Byte value)
        : offset_(offset), width_(width), value_(value) {}

    std::uint64_t size_bytes() const noexcept override { return offset_ + sector_bytes; }

private:
    void read_blocks(std::uint64_t offset, std::span<Byte> buffer) const override {
        check(offset == offset_ && buffer.size() == sector_bytes);
        std::fill(buffer.begin(), buffer.end(), Byte{0});
        std::fill_n(buffer.begin(), width_, value_);
    }
    std::uint64_t offset_;
    std::size_t width_;
    Byte value_;
};

void check_last_row(RowId last) {
    const SeparateScaleLayout layout(last + 1, 32);
    LastSectorFile codes(last * 32, 32, 0x38), scales(last, 1, 128);
    CoalescedReadPlanner planner(layout, 2);
    TableIoReader reader(layout, {codes}, {scales}, 2, 4096);
    std::array<float, 64> result{};
    const RowId ids[]{last, last};
    reader.read_decoded(planner.plan(ids), result);
    check(std::all_of(result.begin(), result.end(), [](float value) { return value == 2; }));
    if (last) {
        const RowId endpoints[]{last, 0};
        const auto& wide_plan = planner.plan(endpoints, UINT64_MAX);
        check(wide_plan.max_extent_bytes() == last * 32 + 4096);
        expect_error<std::length_error>([&] { reader.read_decoded(wide_plan, result); });
    }
}

int main() {
    check_last_row(0);
    check_last_row(RowId{1} << 32);
    const TableData table(1367, 96);
    CountingFile codes(table.codes), scales(table.scales);
    TableIoReader reader(table.layout, {codes}, {scales}, 6, 8192);
    // Construction validates the last sector of each padded tensor.
    check(codes.reads.size() == 1 && scales.reads.size() == 1);
    codes.reads.clear();
    scales.reads.clear();
    CoalescedReadPlanner planner(table.layout, 7);
    const auto& empty = planner.plan({});
    reader.read_raw(empty, {}, {});
    reader.read_decoded(empty, {});
    check(codes.reads.empty() && scales.reads.empty());

    const RowId ids[]{1366, 42, 0, 1365, 42, 1366};
    const auto& plan = planner.plan(ids);
    std::array<Byte, 6 * 96 + 1> raw_codes{};
    std::array<Byte, 6 * 3 + 1> raw_scales{};
    std::array<float, 6 * 96 + 1> decoded{};
    raw_codes.back() = raw_scales.back() = 231;
    decoded.back() = 17;
    reader.read_raw(plan, raw_codes, raw_scales);
    check(codes.reads.size() == 2 && scales.reads.size() == 1);
    check(codes.reads[0] == ByteRange{0, 8192});
    check(codes.reads[1] == ByteRange{31 * 4096, 8192});
    check(scales.reads[0] == ByteRange{0, 8192});
    reader.read_decoded(plan, decoded);
    check(codes.reads.size() == 4 && scales.reads.size() == 2);
    check(raw_codes.back() == 231 && raw_scales.back() == 231 && decoded.back() == 17);

    for (std::size_t i = 0; i < std::size(ids); ++i) {
        for (std::size_t j = 0; j < 96; ++j) {
            const auto code = table.codes[ids[i] * 96 + j];
            const auto scale = table.scales[ids[i] * 3 + j / 32];
            check(raw_codes[i * 96 + j] == code);
            check(raw_scales[i * 3 + j / 32] == scale);
            check(std::bit_cast<std::uint32_t>(decoded[i * 96 + j]) ==
                  std::bit_cast<std::uint32_t>(decode_value(code, scale)));
        }
    }
    expect_error<std::length_error>([&] {
        reader.read_raw(plan, std::span(raw_codes).first(575), raw_scales);
    });
    expect_error<std::length_error>([&] {
        reader.read_raw(plan, raw_codes, std::span(raw_scales).first(17));
    });
    expect_error<std::length_error>([&] {
        reader.read_decoded(plan, std::span(decoded).first(575));
    });
    expect_error<std::length_error>([&] {
        reader.read_raw(planner.plan(ids, UINT64_MAX), raw_codes, raw_scales);
    });
    expect_error<std::length_error>([&] {
        reader.read_decoded(planner.plan(std::array<RowId, 7>{}), decoded);
    });
    CoalescedReadPlanner different({1368, 96}, 6);
    expect_error<std::invalid_argument>([&] {
        reader.read_decoded(different.plan(ids), decoded);
    });
    check(codes.reads.size() == 4 && scales.reads.size() == 2);
}
