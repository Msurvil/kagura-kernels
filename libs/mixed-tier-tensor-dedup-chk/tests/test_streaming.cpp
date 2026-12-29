#include "support.hpp"

using namespace test;

int main() {
    Files files;
    Verifier verifier(3);
    constexpr auto chunk = Verifier::chunk_size;
    constexpr auto length = chunk * 2 + 7;
    const auto raw = ramp(length);
    const auto original = files.write(manifest({{"gate", {length}, 24, raw}}));
    const auto same = files.write(manifest({{"gate", {length}, 24, raw}}, 61));
    for (const auto bit_position : std::array<std::size_t, 5>{0, chunk - 1, chunk, 2 * chunk, length - 1}) {
        auto changed = raw;
        changed[bit_position] ^= std::byte{0x04};
        const auto edited = files.write(manifest({{"gate", {length}, 24, changed}}));
        std::array inputs{Archive(original), Archive(edited), Archive(same)};
        const auto& a = inputs[0].tensors().front();
        const auto& b = inputs[1].tensors().front();
        const auto& c = inputs[2].tensors().front();

        Sha256::Digest digest{};
        const auto initial = digest;
        CHECK(!verifier.equal_bytes(inputs[0], a, inputs[1], b, &digest));
        CHECK(digest == initial);
        CHECK(verifier.equal_bytes(inputs[0], a, inputs[2], c, &digest));
        Sha256 sha;
        sha.update(raw);
        CHECK(sha.digest() == digest);
        CHECK(verifier.fast_hash(inputs[0], a) != verifier.fast_hash(inputs[1], b));

        Events events;
        const auto stats = verifier.verify(inputs, events);
        CHECK(stats.duplicate_bytes == length);
        CHECK(stats.unique_tensors == 2);
        CHECK(stats.shared_tensors == 1);
        CHECK(stats.differences == 1);
        CHECK(events.diffs[0].reason == Mismatch::bytes);
        CHECK(events.refs[0].secondary.archive == 2);
        CHECK(events.refs[0].sha256 == digest);
    }

    for (const auto n : {chunk - 1, chunk, chunk + 1, 2 * chunk}) {
        const auto path = files.write(manifest({{"gate", {n}, 24, ramp(n)}}));
        std::array inputs{Archive(path), Archive(path)};
        Events events;
        const auto stats = verifier.verify(inputs, events);
        CHECK(stats.duplicate_bytes == n);
        CHECK(stats.total_bytes == 2 * n);
        CHECK(stats.differences == 0);
        if (n == chunk + 1) {
            CHECK(hex(events.refs[0].sha256) ==
                  "2deb0bd2129a9d3aed91e3cff58b3993752be549642890a3e853ec1065f9b617");
        }
    }
    // A short read after indexing is an I/O failure, never a byte mismatch.
    std::array truncated{Archive(original), Archive(same)};
    std::filesystem::resize_file(same, chunk);
    Sink sink;
    rejects([&] { (void)verifier.verify(truncated, sink); });
}
