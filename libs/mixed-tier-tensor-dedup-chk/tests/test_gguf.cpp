#include "support.hpp"

using namespace test;

int main() {
    Files files;
    Bytes kv;
    string_field(kv, "model.description");
    number(kv, 8, 4);
    string_field(kv, "fixture");
    string_field(kv, "layers");
    number(kv, 9, 4);
    number(kv, 8, 4);
    number(kv, 2);
    string_field(kv, "");
    string_field(kv, "gate");
    string_field(kv, "flags");
    number(kv, 9, 4);
    number(kv, 2, 4);
    number(kv, 2);
    number(kv, 0x12345678, 4);
    string_field(kv, "general.alignment");
    number(kv, 4, 4);
    number(kv, 64, 4);

    std::vector<Entry> entries{
        {"gate", {32, 2}, 2, ramp(36)}, {"up", {256, 2}, 12, ramp(288)},
        {"dense", {2, 3, 4}, 0, ramp(96)}, {"bias", {10}, 1, ramp(20)}};
    auto file = gguf(entries, 4, kv, 64);
    std::reverse(entries.begin(), entries.end());
    std::array inputs{Archive(files.write(file)), Archive(files.write(manifest(entries, 5)))};
    const auto index = inputs[0].tensors();
    CHECK(index.size() == entries.size());
    CHECK(index[0].offset + 20 == file.size());
    CHECK(index[2].offset % 64 == 0);
    CHECK(index[3].offset == index[2].offset + 64);
    CHECK(index[1].offset == index[3].offset + 320);
    Events events;
    Verifier verifier(2);
    const auto stats = verifier.verify(inputs, events);
    CHECK(stats.duplicate_bytes == 440);
    CHECK(stats.shared_tensors == 4);
    CHECK(stats.unique_tensors == 4);
    CHECK(stats.dedup_ratio() == 0.5);
    CHECK(stats.differences == 0);
    CHECK(events.refs.size() == 4);
    for (std::size_t i = 0; i < events.refs.size(); ++i) {
        CHECK(events.refs[i].name == index[i].name);
        CHECK(events.refs[i].primary.offset == index[i].offset);
        CHECK(events.refs[i].secondary.offset == inputs[1].tensors()[i].offset);
    }

    // The length of a quantized row excludes all alignment padding.
    const std::array<std::uint32_t, 16> widths{0, 0, 18, 20, 0, 0, 22, 24, 34, 36, 84, 110, 144, 176, 210, 292};
    for (std::uint32_t i = 2; i < widths.size(); ++i) {
        if (widths[i] == 0) {
            continue;
        }
        const auto data = gguf({{"x", {i < 10 ? 32u : 256u}, i, ramp(widths[i])}});
        Archive input(files.write(data));
        CHECK(input.tensors()[0].byte_length == widths[i]);
        CHECK(input.tensors()[0].offset == 64);
    }
    file.pop_back();
    files.invalid(file);
    files.invalid(gguf({{"bad", {16, 2}, 2, ramp(18)}}));
    files.invalid(gguf({{"bad", {1}, 999, ramp(16)}}));
    files.invalid(gguf({{"bad", {0}, 0, {}}}));
    files.invalid(gguf({{"bad", {}, 0, ramp(4)}}));
}
