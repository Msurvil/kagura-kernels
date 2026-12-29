#include "memory.hpp"

using namespace test;

int main() {
    for (const std::size_t count : {0u, 1u, 65u}) {
        auto options = settings();
        options.buffer_count = count;
        rejects([&] { (void)StreamCopier(options); });
    }
    for (const auto size : {std::size_t(0), SIZE_MAX}) {
        auto options = settings();
        options.buffer_size = size;
        rejects([&] { (void)StreamCopier(options); });
        options = settings();
        options.checkpoint_bytes = size ? UINT64_MAX : 0;
        rejects([&] { (void)StreamCopier(options); });
    }
    Memory io(1);
    detail::Pool pool(settings());
    rejects([&] { (void)detail::pump(io, pool, Sha256::max_bytes + 1, 1, {}); });
    rejects([&] { (void)detail::pump(io, pool, 1, 0, {}); });
    Sha256 state;
    state.update(io.source);
    rejects([&] { (void)detail::pump(io, pool, 0, 64, state); });

    CHECK(hex(parse_digest(std::string(64, 'A'))) == std::string(64, 'a'));
    rejects([] { (void)parse_digest(std::string(63, '0')); });
    rejects([] { (void)parse_digest(std::string(65, '0')); });
    rejects([] { (void)parse_digest(std::string(64, 'g')); });

    Directory dir("bounds");
    const auto src = dir / "src", dest = dir / "dest";
    const auto data = pattern(100);
    store(src, data);
    const StreamCopier copier(settings());
    rejects([&] { (void)copier.copy(src, src); });
    rejects([&] { (void)copier.copy(dir / "missing", dest); });
    rejects([&] { (void)copier.copy(dir.path, dest); });
    rejects([&] { (void)copier.copy(src, dir.path); });
    rejects([&] { (void)copier.copy(src, {}); });
    CHECK(load(src) == data);
    store(dir / "dest.copy.part", data);
    rejects([&] { (void)copier.copy(src, dest); });
    CHECK(!fs::exists(dest) && load(dir / "dest.copy.part") == data);
}
