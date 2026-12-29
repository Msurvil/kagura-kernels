#include "test.hpp"

#include <fstream>
#include <sstream>

namespace test {

std::string manifest(const gsv::Report& a, const gsv::Report* b = nullptr) {
    std::ostringstream stream;
    gsv::write_manifest(stream, a, b);
    return stream.str();
}

void check(const std::string& text, const gsv::Report& a, const gsv::Report* b = nullptr) {
    std::istringstream stream(text);
    gsv::check_manifest(stream, a, b);
}

void cases() {
    using fixture::Fault;
    using gsv::Code;
    constexpr std::pair<Fault, Code> faults[]{
        {Fault::overlap, Code::overlap}, {Fault::misalignment, Code::alignment},
        {Fault::truncation, Code::truncated}, {Fault::payload_flip, Code::integrity},
        {Fault::missing_shard, Code::split}
    };
    fixture::TempDir dir;
    const auto primary = dir.path / "primary", companion = dir.path / "companion";
    fixture::make_set(primary);
    fixture::make_set(companion, 2, true);
    const auto baseline = gsv::verify(primary, {true});
    const auto other = gsv::verify(companion, {true});
    const auto trusted = test::manifest(baseline);
    const auto pair = test::manifest(baseline, &other);
    test::check(pair, baseline, &other);
    test::rejects(Code::integrity, [&] { test::check(pair, baseline); });
    test::rejects(Code::integrity, [&] { test::check(pair, other, &baseline); });
    test::rejects(Code::integrity, [&] { test::check(trusted + "extra", baseline); });
    test::rejects(Code::integrity, [&] { test::check(trusted.substr(0, trusted.size() - 1), baseline); });
    std::string crlf;
    for (char c : trusted) {
        if (c == '\n') {
            crlf += '\r';
        }
        crlf += c;
    }
    test::check(crlf, baseline);

    unsigned detected = 0;
    for (const auto& [fault, code] : faults) {
        const auto path = dir.path / ("fault" + std::to_string(detected));
        const auto files = fixture::make_set(path);
        const std::array<fixture::Path, 3> shuffled{files[2].path, files[1].path, files[0].path};
        CHECK(test::manifest(gsv::verify(shuffled)) == trusted);
        fixture::inject(files, fault);
        test::rejects(code, [&] {
            const auto actual = gsv::verify(path);
            if (fault == Fault::payload_flip) {
                const auto& before = baseline.digests[1];
                const auto& after = actual.digests[1];
                CHECK(before.file.crc32c != after.file.crc32c);
                CHECK(before.file.sha256 != after.file.sha256);
                CHECK(before.tensors[0].crc32c != after.tensors[0].crc32c);
                CHECK(before.tensors[0].sha256 != after.tensors[0].sha256);
                CHECK(before.tensors[1] == after.tensors[1]);
            }
            test::check(trusted, actual);
        });
        ++detected;
    }
    CHECK(detected == 5);
    std::cout << "Detected " << detected << "/5 injected faults\n";

    const auto path = dir.path / "gaps.gguf";
    const auto file = fixture::generate(path, {{"a", {1}, 24}, {"b", {1}, 24}});
    const auto before = gsv::verify(path);
    for (auto pos : {file.data_start - 1, file.starts[0] + 1}) {
        fixture::flip(path, pos);
        const auto current = gsv::verify(path);
        CHECK(before.digests[0].tensors == current.digests[0].tensors);
        CHECK(before.digests[0].file != current.digests[0].file);
        test::rejects(Code::integrity, [&] { test::check(test::manifest(before), current); });
        fixture::flip(path, pos);
    }
    std::ofstream(path, std::ios::binary | std::ios::app).put('x');
    const auto after = gsv::verify(path);
    CHECK(before.digests[0].file != after.digests[0].file);
    CHECK(before.digests[0].tensors == after.digests[0].tensors);
}

} // namespace test

int main() { return test::run(test::cases); }
