#include "test.hpp"

namespace test {

void cases() {
    using gsv::Code;
    using fixture::Header;
    fixture::TempDir dir;
    const auto file = dir.path / "metadata.gguf";
    const std::vector<fixture::Spec> tensors{{"x.weight", {256, 3}, 12}};
    for (bool big : {false, true}) {
        Header h;
        h.big = big;
        h.split(0, 1, 1);
        h.text("general.architecture", "network");
        h.text("general.name", std::string(900, 'x'));
        for (unsigned tag = 0; tag <= 12; ++tag) {
            if (tag != 8 && tag != 9) {
                constexpr unsigned sizes[]{1,1,2,2,4,4,4,1,0,0,8,8,8};
                h.integer("key" + std::to_string(tag), 1, tag, sizes[tag]);
            }
        }
        h.key("nested", 9);
        h.put(9);
        h.put(2, 8);
        h.put(8);
        h.put(2, 8);
        h.str("token");
        h.str("");
        h.put(7);
        h.put(4097, 8);
        h.bytes.append(4097, '\1');
        h.key("empty", 9);
        h.put(6);
        h.put(0, 8);
        fixture::generate(file, tensors, h, 4096);
        const auto archive = gsv::inspect(file, {true});
        CHECK(archive.architecture == "network");
        CHECK(archive.shards.front().tensors.front().bytes == 432);
        CHECK(archive.shards.front().alignment == 4096);
    }
    const auto invalid = [&](Code code, const Header& h) {
        fixture::generate(file, tensors, h);
        test::rejects(code, [&] { (void)gsv::inspect(file); });
    };
    Header h;
    h.text("general.alignment", "32");
    invalid(Code::schema, h);
    for (unsigned value : {0u, 1u, 31u, 44u}) {
        h = {};
        h.integer("general.alignment", value);
        invalid(Code::alignment, h);
    }
    fixture::generate(file, tensors, {}, 48);
    CHECK(gsv::inspect(file).shards.front().data_offset % 48 == 0);
    h = {};
    h.integer("general.architecture", 1);
    invalid(Code::schema, h);
    h = {};
    h.integer("key", 1);
    h.integer("key", 2);
    invalid(Code::duplicate, h);
    h = {};
    h.integer("flag", 2, 7, 1);
    invalid(Code::schema, h);
    h = {};
    h.key("values", 9);
    h.put(99);
    h.put(0, 8);
    invalid(Code::schema, h);
    h = {};
    h.key("huge", 9);
    h.put(12);
    h.put(UINT64_MAX, 8);
    invalid(Code::truncated, h);
    h = {};
    h.key("huge", 8);
    h.put(UINT64_MAX, 8);
    invalid(Code::truncated, h);
    h = {};
    h.key("deep", 9);
    for (int i = 0; i < 18; ++i) {
        h.put(9);
        h.put(1, 8);
    }
    invalid(Code::limit, h);
    h = {};
    h.key("", 17);
    invalid(Code::schema, h);
    h = {};
    h.key("unknown", 13);
    invalid(Code::schema, h);

    const auto corrupt = [&](unsigned pos, unsigned width, fixture::U64 value, Code code) {
        fixture::generate(file, tensors);
        fixture::patch(file, pos, value, width);
        test::rejects(code, [&] { (void)gsv::inspect(file); });
    };
    corrupt(0, 1, 0, Code::magic);
    corrupt(4, 4, 2, Code::version);
    corrupt(8, 8, UINT64_MAX, Code::limit);
    corrupt(16, 8, UINT64_MAX, Code::limit);
    corrupt(24, 8, 65, Code::schema);
    corrupt(32, 1, 0, Code::schema);
    corrupt(40, 4, 5, Code::shape);
    corrupt(44, 8, 255, Code::shape);
    corrupt(52, 8, UINT64_MAX, Code::overflow);
    corrupt(60, 4, 255, Code::dtype);
    std::filesystem::resize_file(file, 23);
    test::rejects(Code::truncated, [&] { (void)gsv::inspect(file); });
}

} // namespace test

int main() { return test::run(test::cases); }
