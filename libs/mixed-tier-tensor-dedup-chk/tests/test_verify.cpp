#include "support.hpp"

using namespace test;

int main() {
    Files files;
    const Entry zero{"zero", {0}, 1, {}};
    const Entry gate{"gate", {3}, 24, bytes("abc")};
    const Entry dense{"dense", {2}, 24, bytes("aa")};
    const Entry other{"dense", {2}, 24, bytes("ab")};
    const Entry extra{"extra", {1}, 24, bytes("X")};
    const Entry only{"only", {1}, 24, bytes("X")};
    std::array inputs{
        Archive(files.write(manifest({only, zero, gate, dense}))),
        Archive(files.write(manifest({gate, other, extra, zero}, 73))),
        Archive(files.write(manifest({other, zero, gate, extra}))),
        Archive(files.write(manifest({zero, gate, dense, only}, 4)))};

    Verifier verifier(inputs.size());
    Events events;
    const auto stats = verifier.verify(inputs, events);
    CHECK(stats.shared_tensors == 10);
    CHECK(stats.unique_tensors == 6);
    CHECK(stats.total_bytes == 24);
    CHECK(stats.duplicate_bytes == 15);
    CHECK(stats.dedup_ratio() == 0.625);
    CHECK(stats.differences == 6);
    const std::vector<Difference> expected_diffs{
        {"dense", 1, Mismatch::bytes}, {"dense", 2, Mismatch::bytes},
        {"extra", 1, Mismatch::extra}, {"extra", 2, Mismatch::extra},
        {"only", 1, Mismatch::missing}, {"only", 2, Mismatch::missing}};
    CHECK(events.diffs == expected_diffs);
    struct Expected {
        std::string_view name;
        std::size_t from;
        std::size_t to;
    };
    const std::vector<Expected> expected_refs{
        {"dense", 2, 1}, {"dense", 3, 0}, {"extra", 2, 1},
        {"gate", 1, 0}, {"gate", 2, 0}, {"gate", 3, 0}, {"only", 3, 0},
        {"zero", 1, 0}, {"zero", 2, 0}, {"zero", 3, 0}};
    CHECK(events.refs.size() == expected_refs.size());
    for (std::size_t i = 0; i < events.refs.size(); ++i) {
        const auto& ref = events.refs[i];
        const auto [name, from, to] = expected_refs[i];
        CHECK(ref.name == name);
        CHECK(ref.secondary.archive == from);
        CHECK(ref.primary.archive == to);
        for (const auto loc : {ref.secondary, ref.primary}) {
            const auto index = inputs[loc.archive].tensors();
            const auto item = std::find_if(index.begin(), index.end(),
                                           [name](const auto& t) { return t.name == name; });
            CHECK(item != index.end());
            CHECK(loc.offset == item->offset);
            CHECK(ref.byte_length == item->byte_length);
        }
    }
    CHECK(events.refs[3].fast_hash == 0x44bc2cf5ad770999ULL);
    CHECK(hex(events.refs[3].sha256) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(events.refs[3].sha256 == events.refs[5].sha256);
    CHECK(events.refs[9].sha256 == Sha256{}.digest());
    Events repeat;
    CHECK(verifier.verify(inputs, repeat) == stats);
    CHECK(events.refs == repeat.refs);
    CHECK(events.diffs == repeat.diffs);

    const auto raw = bytes("same");
    const auto a = manifest({{"shape", {1, 4}, 1, raw}, {"dtype", {4}, 1, raw},
                             {"length", {4}, 1, raw}, {"rank", {4}, 1, raw}});
    const auto b = manifest({{"shape", {4, 1}, 1, raw}, {"dtype", {4}, 30, raw},
                             {"length", {4}, 1, bytes("same+")}, {"rank", {4, 1}, 1, raw}});
    std::array changed{Archive(files.write(a)), Archive(files.write(b))};
    Events mismatches;
    const auto different = verifier.verify(changed, mismatches);
    CHECK(different.duplicate_bytes == 0);
    CHECK(different.unique_tensors == 8);
    CHECK(mismatches.refs.empty());
    const std::vector<Difference> expected_metadata{
        {"dtype", 1, Mismatch::dtype}, {"length", 1, Mismatch::length},
        {"rank", 1, Mismatch::shape}, {"shape", 1, Mismatch::shape}};
    CHECK(mismatches.diffs == expected_metadata);
}
