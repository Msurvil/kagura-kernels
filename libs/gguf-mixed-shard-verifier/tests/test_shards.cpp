#include "test.hpp"

namespace test {

void cases() {
    using gsv::Code;
    using fixture::Header;
    fixture::TempDir dir;
    test::rejects(Code::split, [&] { (void)gsv::inspect(dir.path); });
    const auto parts = fixture::make_set(dir.path);
    std::vector<fixture::Path> paths{parts[2].path, parts[0].path, parts[1].path};
    const auto result = gsv::inspect(paths);
    CHECK(result.shards.size() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(result.shards[i].index == i);
        CHECK(result.shards[i].path == parts[i].path);
    }
    test::rejects(Code::split, [&] { (void)gsv::inspect(paths.front()); });
    paths[2] = paths[0];
    test::rejects(Code::split, [&] { (void)gsv::inspect(paths); });

    const auto a = dir.path / "a", b = dir.path / "b";
    paths = {a, b};
    Header base;
    base.split(0, 2, 2);
    base.text("general.architecture", "demo");
    base.integer("demo.block_count", 2);
    fixture::generate(a, {{"a", {32}, 2}}, base);
    Header h;
    h.split(1, 2, 2);
    fixture::generate(b, {{"a", {64}, 3}}, h);
    test::rejects(Code::duplicate, [&] { (void)gsv::inspect(paths); });
    h.text("general.architecture", "other");
    fixture::generate(b, {{"b", {64}, 3}}, h);
    test::rejects(Code::topology, [&] { (void)gsv::inspect(paths); });
    h = {};
    h.split(1, 2, 2);
    h.integer("demo.block_count", 1);
    fixture::generate(b, {{"b", {64}, 3}}, h);
    test::rejects(Code::topology, [&] { (void)gsv::inspect(paths); });

    const auto bad_split = [&](unsigned index, unsigned count, unsigned total, bool big = false) {
        Header split;
        split.big = big;
        split.split(index, count, total);
        fixture::generate(b, {{"b", {64}, 3}}, split);
        test::rejects(Code::split, [&] { (void)gsv::inspect(paths); });
    };
    bad_split(1, 0, 2);
    bad_split(2, 2, 2);
    bad_split(1, 3, 2);
    bad_split(1, 2, 3);
    bad_split(1, 2, 0xffffffffu);
    bad_split(1, 2, 2, true);
    h = {};
    h.integer("split.no", 1, 2, 2);
    fixture::generate(b, {}, h);
    test::rejects(Code::split, [&] { (void)gsv::inspect(paths); });
    h = {};
    h.integer("split.count", 2);
    fixture::generate(b, {}, h);
    test::rejects(Code::schema, [&] { (void)gsv::inspect(paths); });
    h = {};
    h.split(1, 2, 2);
    fixture::generate(b, {}, h);
    test::rejects(Code::missing, [&] { (void)gsv::inspect(paths); });
    fixture::generate(a, {{"a", {32}, 2}, {"a", {32}, 8}});
    test::rejects(Code::duplicate, [&] { (void)gsv::inspect(a); });
    fixture::generate(a, {{"solo", {3}, 1}});
    CHECK(gsv::inspect(a).shards.front().alignment == 32);
    test::rejects(Code::io, [&] { (void)gsv::inspect(dir.path / "absent"); });
}

} // namespace test

int main() { return test::run(test::cases); }
