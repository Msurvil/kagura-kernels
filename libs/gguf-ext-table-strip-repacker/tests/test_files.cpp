#include "harness.hpp"

namespace fs = std::filesystem;

namespace {

void fixture(const fs::path& path) {
    const auto file = test::sample();
    gguf::FileOutput out(path);
    out.write(file.data);
    out.commit();
}

void filesystem_test() {
    using namespace gguf;
    const fs::path src("test_files.original.gguf");
    const fs::path dst("test_files.kept.gguf");
    const fs::path side("test_files.side.gguf");
    fixture(src);
    test::rejects([&]{ FileOutput duplicate(src); });
    const auto data = test::sample();
    {
        FileInput input(src);
        CHECK(input.size() == data.size());
        std::array<std::byte, 8> buf;
        for (auto pos : {input.size() - 8, std::uint64_t{0}, std::uint64_t{29}}) {
            input.read_at(pos, buf);
            CHECK(std::memcmp(buf.data(), data.data.data() + pos, buf.size()) == 0);
        }
        test::rejects([&]{ input.read_at(input.size() - 1, buf); });
        FileOutput out(dst);
        FileOutput removed(side);
        StripFilter filter;
        filter.add_exact("ext.embed");
        Repacker worker;
        const auto report = worker.repack(input, out, filter, {4096}, &removed);
        out.close();
        removed.close();
        test::rejects([&]{ out.write(buf); });
        const FileInput kept(dst), stripped(side);
        CHECK(kept.size() == report.bytes_after && stripped.size() == report.sidecar_bytes);
        worker.verify(input, kept, filter, {4096}, &stripped);
        out.commit();
        // Leave the sidecar uncommitted to exercise cleanup after a closed write.
    }
    CHECK(!fs::exists(side));
    {
        FileOutput abandoned(side);
        abandoned.write(data.data);
    }
    CHECK(!fs::exists(side));
    CHECK(fs::remove(src));
    CHECK(fs::remove(dst));
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2) fixture(argv[1]);
    else filesystem_test();
}
