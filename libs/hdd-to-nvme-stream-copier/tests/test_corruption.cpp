#include "support.hpp"

using namespace test;

int main() {
    Directory dir("corruption");
    const auto src = dir / "src", dest = dir / "dest";
    const auto part = dir / "dest.copy.part", manifest = dir / "dest.copy.ckpt";
    const auto data = pattern(235611);
    const auto sentinel = pattern(37);
    store(src, data);
    store(dest, sentinel);
    auto options = settings();
    options.progress = pause;
    CHECK(!StreamCopier(options).copy(src, dest).published);
    options.progress = nullptr;
    const auto original = load(part), saved = load(manifest);
    auto expect_failure = [&] {
        rejects([&] { (void)StreamCopier(options).copy(src, dest); });
        CHECK(load(dest) == sentinel);
    };

    auto changed = original;
    changed[173] ^= std::byte{0x80};
    store(part, changed);
    expect_failure();
    CHECK(load(part) == changed);
    fs::resize_file(part, original.size() - 1);
    expect_failure();
    store(part, original);
    for (const auto index : {0, 8, 55, 63, 75, 127}) {
        auto broken = saved;
        broken[index] ^= std::byte{1};
        store(manifest, broken);
        expect_failure();
    }
    fs::resize_file(manifest, 27);
    expect_failure();
    store(manifest, saved);

    options.expected_sha256 = Digest{};
    expect_failure();
    CHECK(load(part) == data);
    options.expected_sha256 = hash(data);
    const auto result = StreamCopier(options).copy(src, dest);
    CHECK(result.published && result.resumed_from == data.size());
    CHECK(hash_file(dest) == result.sha256);
    auto damaged = data;
    damaged.back() ^= std::byte{1};
    store(dest, damaged);
    CHECK(hash_file(dest) != result.sha256);

#ifndef _WIN32
    // POSIX locks are advisory. Detect an outside writer at a checkpoint
    // even if it leaves the length unchanged. Windows denies shared writes.
    auto interference = settings();
    auto target = dir / "busy.copy.part";
    interference.context = &target;
    interference.progress = [](std::uint64_t, std::uint64_t, void* context) {
        const auto& path = *static_cast<fs::path*>(context);
        auto altered = load(path);
        altered.front() ^= std::byte{1};
        store(path, altered);
        fs::last_write_time(path, fs::last_write_time(path) - std::chrono::hours(1));
        return true;
    };
    rejects([&] { (void)StreamCopier(interference).copy(src, dir / "busy"); });
    CHECK(!fs::exists(dir / "busy"));
    rejects([&] { (void)StreamCopier(settings()).copy(src, dir / "busy"); });
#endif

    // A same-size replacement must not be joined to the old prefix.
    options.progress = pause;
    CHECK(!StreamCopier(options).copy(src, dir / "next").published);
    store(dir / "different", damaged);
    rejects([&] { (void)StreamCopier(options).copy(dir / "different", dir / "next"); });
    fs::resize_file(src, 37);
    rejects([&] { (void)StreamCopier(options).copy(src, dir / "next"); });
    CHECK(!fs::exists(dir / "next"));
}
