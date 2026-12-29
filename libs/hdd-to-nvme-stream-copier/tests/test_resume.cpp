#include "support.hpp"

using namespace test;

int main() {
    Directory dir("resume");
    const auto src = dir / "input", dest = dir / "out", part = dir / "out.copy.part";
    const auto manifest = dir / "out.copy.ckpt";
    const auto data = pattern(810123);
    const auto sentinel = pattern(12);
    store(src, data);
    store(dest, sentinel);
    auto options = settings();
    const auto stride = options.checkpoint_bytes;
    options.progress = pause;
    const auto first = StreamCopier(options).copy(src, dest);
    CHECK(!first.published && first.completed == stride && first.resumed_from == 0);
    CHECK(load(dest) == sentinel);
    CHECK(load(part) == Bytes(data.begin(), data.begin() + stride));
    CHECK(hash_file(part) == first.sha256);

    // Identical checkpoints regardless of scheduling or pool geometry.
    options.buffer_size = 55;
    options.buffer_count = 2;
    const auto other = StreamCopier(options).copy(src, dir / "other");
    CHECK(other.sha256 == first.sha256);
    CHECK(load(manifest) == load(dir / "other.copy.ckpt"));

    // A crash can leave uncommitted data and a half-written temporary manifest.
    fs::resize_file(part, stride + 567);
    store(dir / "out.copy.ckpt.tmp", pattern(7));
    options.buffer_size = 262144;
    const auto second = StreamCopier(options).copy(src, dest);
    CHECK(!second.published && second.resumed_from == stride && second.completed == 2 * stride);
    CHECK(load(part) == Bytes(data.begin(), data.begin() + 2 * stride));
    const auto saved = load(manifest);
    CHECK(saved.size() == 64 + 2 * 32 + 32);
    CHECK(std::equal(first.sha256.begin(), first.sha256.end(), saved.begin() + 64));
    CHECK(std::equal(second.sha256.begin(), second.sha256.end(), saved.begin() + 96));

    options.progress = nullptr;
    options.expected_sha256 = hash(data);
    const auto final = StreamCopier(options).copy(src, dest);
    CHECK(final.published && final.resumed_from == 2 * stride && final.sha256 == hash(data));
    CHECK(load(dest) == data && !fs::exists(manifest) && !fs::exists(part));

    // Simulate stopping between publishing the file and removing the manifest.
    options.progress = [](std::uint64_t n, std::uint64_t total, void*) { return n != total; };
    const auto full = StreamCopier(options).copy(src, dir / "late");
    CHECK(!full.published && full.completed == data.size());
    fs::rename(dir / "late.copy.part", dir / "late");
    const auto recovered = StreamCopier(options).copy(src, dir / "late");
    CHECK(recovered.published && recovered.resumed_from == data.size());
    CHECK(load(dir / "late") == data && !fs::exists(dir / "late.copy.ckpt"));
}
