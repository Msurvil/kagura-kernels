#include "support.hpp"

using namespace test;

int main() {
    Directory dir("files");
    const auto source = dir / "archive.dat";
    const auto dest = dir / "output.dat";
    const auto sentinel = pattern(17);
    for (const auto length : {0, 1, 4095, 4096, 4097, 65539, 65540, 3145739, 17825809}) {
        const auto data = pattern(length);
        store(source, data);
        store(dest, sentinel);
        Options options = length > 4000000 ? Options{} : settings();
        options.expected_sha256 = hash(data);
        const auto result = StreamCopier(options).copy(source, dest);
        CHECK(result.published && result.completed == data.size() && result.resumed_from == 0);
        CHECK(result.sha256 == options.expected_sha256);
        CHECK(load(source) == data);
        CHECK(load(dest) == data);
        CHECK(hash_file(dest) == result.sha256);
        CHECK(!fs::exists(dir / "output.dat.copy.part"));
        CHECK(!fs::exists(dir / "output.dat.copy.ckpt"));
        CHECK(!fs::exists(dir / "output.dat.copy.ckpt.tmp"));
    }
}
