#include "harness.hpp"

#include <cmath>

using namespace gguf;
using test::Memory;

namespace {

void compare_partition(const Memory& source, const Memory& result,
                       const StripFilter& filter, bool removed, std::uint32_t alignment) {
    const auto before = inspect(source);
    const auto after = inspect(result);
    CHECK(after.order == before.order && after.alignment == alignment);
    CHECK(after.data_offset % alignment == 0 && after.file_size % alignment == 0);
    CHECK(after.metadata_count == before.metadata_count +
          (!before.alignment_value && alignment != default_alignment));
    Decoder old_values(source, before.order, 24);
    Decoder new_values(result, after.order, 24);
    std::array<char, 64> a, b;
    for (std::uint64_t i = 0; i < before.metadata_count; ++i) {
        const auto original = old_values.metadata(a);
        const auto copy = new_values.metadata(b);
        CHECK(original.key == copy.key && original.type == copy.type);
        if (original.key != "general.alignment")
            CHECK(source.text(original.value) == result.text(copy.value));
    }

    Decoder from(source, before.order, before.tensor_table);
    Decoder to(result, after.order, after.tensor_table);
    std::uint64_t offset = 0, count = 0;
    auto zero = [&](std::uint64_t first, std::uint64_t end) {
        for (auto i = first; i < end; ++i) CHECK(result.data[i] == std::byte{0});
    };
    zero(after.table_end, after.data_offset);
    for (std::uint64_t i = 0; i < before.tensor_count; ++i) {
        const auto old_pos = from.position();
        const auto t = from.tensor();
        if (filter.matches(t.name()) != removed) continue;
        const auto new_pos = to.position();
        const auto copy = to.tensor();
        CHECK(copy.offset == offset && copy.offset % alignment == 0);
        CHECK(source.text({old_pos, t.info_bytes() - 8}) == result.text({new_pos, copy.info_bytes() - 8}));
        CHECK(source.text({before.data_offset + t.offset, t.payload_bytes()}) ==
              result.text({after.data_offset + offset, copy.payload_bytes()}));
        const auto end = offset + t.payload_bytes();
        offset = ((end + alignment - 1) / alignment) * alignment;
        zero(after.data_offset + end, after.data_offset + offset);
        ++count;
    }
    CHECK(count == after.tensor_count && to.position() == after.table_end);
    CHECK(after.data_offset + offset == result.size());
}

void exercise(std::endian order, std::uint32_t in_align, std::uint32_t out_align) {
    const auto input = test::sample(order, in_align);
    const auto alignment = out_align ? out_align : inspect(input).alignment;
    const Options options{out_align};
    StripFilter filter;
    filter.add_prefix("ext.");
    filter.add_glob("*.embed");
    const auto predicted = dry_run(input, filter, options);
    Memory kept, side, again;
    Repacker worker;
    const auto r = worker.repack(input, kept, filter, options, &side);
    CHECK(r.kept_tensors == 2 && r.stripped_tensors == 1);
    CHECK(r.bytes_before == input.size() && r.bytes_after == kept.size());
    CHECK(r.bytes_after == predicted.bytes_after && r.saved_ratio == predicted.saved_ratio);
    CHECK(r.sidecar_bytes == side.size() && r.sidecar_bytes == predicted.sidecar_bytes);
    CHECK(std::abs(r.saved_ratio - (1.0 - double(kept.size()) / double(input.size()))) < 1e-12);
    compare_partition(input, kept, filter, false, alignment);
    compare_partition(input, side, filter, true, alignment);
    worker.verify(input, kept, filter, options, &side);
    worker.repack(input, again, filter, options);
    CHECK(kept.data == again.data);

    const auto h = inspect(kept);
    for (auto i : {h.data_offset + 1, h.tensor_table + 8, h.table_end - 1, kept.size() - 1}) {
        kept.data[i] ^= std::byte{1};
        test::rejects([&]{ worker.verify(input, kept, filter, options); });
        kept.data[i] ^= std::byte{1};
    }
    side.data[inspect(side).data_offset] ^= std::byte{1};
    test::rejects([&]{ worker.verify(input, kept, filter, options, &side); });
    kept.data.push_back(std::byte{});
    test::rejects([&]{ worker.verify(input, kept, filter, options); });
}

} // namespace

int main() {
    for (auto order : {std::endian::little, std::endian::big}) {
        exercise(order, 0, 0);
        exercise(order, 0, 4096);
        exercise(order, 32, 4096);
        exercise(order, 4096, 32);
        exercise(order, 4096, 0);
        exercise(order, 32, 24);
    }
    Repacker worker;
    StripFilter all;
    all.add_glob("*");
    const auto input = test::sample();
    Memory empty, full, none, copy;
    worker.repack(input, empty, all, {}, &full);
    worker.repack(input, copy, {}, {}, &none);
    CHECK(inspect(empty).tensor_count == 0 && empty.data == none.data);
    CHECK(inspect(full).tensor_count == 3 && copy.data == full.data);
    worker.verify(input, empty, all, {}, &full);
    compare_partition(input, full, all, true, 32);
    test::rejects([&]{ worker.repack(input, full, {}, {}, &full); });
    test::rejects([&]{ worker.repack(full, full, {}); });
    test::rejects([&]{ worker.repack(full, empty, {}, {}, &full); });
    test::rejects([&]{ dry_run(input, {}, {3}); });
}
