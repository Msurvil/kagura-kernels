#include "support.hpp"

#include <chrono>
#include <filesystem>
#include <system_error>

using namespace test;
namespace fs = std::filesystem;

namespace {
struct Directory {
    fs::path path = fs::temp_directory_path() /
        ("kvwal-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Directory() { CHECK(fs::create_directory(path)); }
    ~Directory() { std::error_code ec; fs::remove_all(path, ec); }
};
}

int main() {
    Directory dir;
    const auto opt = options(4, 12, 16384);
    std::uint64_t end = 0;
    {
        auto disk = open_directory(dir.path);
        throws<std::system_error>([&] { (void)open_directory(dir.path); });
        Store store(*disk, opt);
        CHECK(store.checkpoint(9, pages({2, 3, 3}, opt.page_bytes)));
        CHECK(store.checkpoint(8, pages({2, 1}, opt.page_bytes)));
        store.compact();
        end = store.stats().wal_bytes;
        CHECK(store.erase(8));
        CHECK(disk->size(File::slab) == alignment + 3 * opt.page_bytes);
        CHECK(disk->size(File::staging) == 0);
        CHECK(disk->size(File::wal) == end + frame_size);
    }
    fs::resize_file(dir.path / "cache.wal", end + frame_size - 1);
    {
        auto disk = open_directory(dir.path);
        auto wrong = opt;
        ++wrong.max_links;
        throws<std::runtime_error>([&] { Store failed(*disk, wrong); });
        Store store(*disk, opt);
        CHECK(store.stats().wal_bytes == end);
        expect(store, 8, {2, 1}, opt.page_bytes);
        expect(store, 9, {2, 3, 3}, opt.page_bytes);
        CHECK(store.references(8, 0) == 2);
        CHECK(store.erase(9));
        CHECK(store.checkpoint(1, pages({4, 5}, opt.page_bytes)));
        store.compact();
    }
    {
        auto disk = open_directory(dir.path);
        Store store(*disk, opt);
        expect(store, 8, {2, 1}, opt.page_bytes);
        expect(store, 9, {}, opt.page_bytes);
        expect(store, 1, {4, 5}, opt.page_bytes);
        CHECK(store.references(8, 0) == 1);
    }
}
