#include "support.hpp"

#include <random>

using namespace test;

namespace {

// A direct in-memory oracle, with no hashing, index merge or cached matches.
bool same(const Entry& a, const Entry& b) {
    return a.dtype == b.dtype && a.shape == b.shape && a.data == b.data;
}

std::uint64_t offset(const Archive& archive, std::string_view name) {
    for (const auto& tensor : archive.tensors()) {
        if (tensor.name == name) {
            return tensor.offset;
        }
    }
    throw std::runtime_error("missing fixture name");
}

} // namespace

int main() {
    Files files;
    std::mt19937 random(66701);
    const std::array<std::string, 6> names{
        std::string("a\0x", 3), "dense", "gate", "gate.1", "up", "up\t%"};
    const std::vector<Entry> variants{
        {"", {0}, 1, {}}, {"", {3}, 24, bytes("abc")}, {"", {3}, 24, bytes("abd")},
        {"", {3, 1}, 24, bytes("abc")}, {"", {3}, 1, bytes("abc")},
        {"", {3}, 24, bytes("abcd")}, {"", {3}, 24, bytes("abc")}};
    Verifier verifier(9);
    for (unsigned trial = 0; trial < 32; ++trial) {
        const std::size_t count = 2 + trial % 8;
        std::vector<std::array<std::optional<Entry>, 6>> originals(count);
        std::vector<Archive> inputs;
        inputs.reserve(count);
        for (auto& row : originals) {
            std::vector<Entry> entries;
            for (std::size_t n = 0; n < names.size(); ++n) {
                if (random() % 4 != 0) {
                    row[n] = variants[random() % variants.size()];
                    row[n]->name = names[n];
                    entries.push_back(*row[n]);
                }
            }
            std::shuffle(entries.begin(), entries.end(), random);
            inputs.emplace_back(files.write(manifest(entries, random() % 32)));
        }
        Events actual;
        const auto stats = verifier.verify(inputs, actual);
        Stats expected;
        for (std::size_t n = 0; n < names.size(); ++n) {
            const auto& baseline = originals[0][n];
            for (std::size_t i = 0; i < count; ++i) {
                const auto& entry = originals[i][n];
                if (entry.has_value() != baseline.has_value()
                    || (entry && !same(*entry, *baseline))) {
                    ++expected.differences;
                }
                if (!entry) {
                    continue;
                }
                expected.total_bytes += entry->data.size();
                std::size_t first = 0;
                for (; first < i; ++first) {
                    const auto& other = originals[first][n];
                    if (other && same(*entry, *other)) {
                        break;
                    }
                }
                if (first == i) {
                    ++expected.unique_tensors;
                } else {
                    const auto& ref = actual.refs.at(static_cast<std::size_t>(expected.shared_tensors));
                    CHECK(ref.name == names[n]);
                    CHECK((ref.secondary == Location{i, offset(inputs[i], names[n])}));
                    CHECK((ref.primary == Location{first, offset(inputs[first], names[n])}));
                    CHECK(ref.byte_length == entry->data.size());
                    ++expected.shared_tensors;
                    expected.duplicate_bytes += entry->data.size();
                }
            }
        }
        CHECK(actual.diffs.size() == expected.differences);
        CHECK(actual.refs.size() == expected.shared_tensors);
        CHECK(stats == expected);
    }
}
