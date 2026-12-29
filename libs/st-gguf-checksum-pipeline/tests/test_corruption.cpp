#include "support.hpp"

int main() {
    using stgguf::Target;
    test::Dir dir("corruption");
    auto paths = test::archive(dir);
    auto out = dir / "g";
    auto ckpt = dir / "g.convert.ckpt";
    auto part = dir / "g.part";
    auto manifest = dir / "g.ndjson";
    test::write_file(out, "old");
    test::write_file(manifest, "previous");
    const auto result = stgguf::convert(paths, out, {Target::f16, 2});
    test::check(!result.complete);
    const auto journal = test::read_file(ckpt);
    const auto payload = test::read_file(part);
    auto run = [&] { (void)stgguf::convert(paths, out, {Target::f16}); };
    test::rejects([&] { (void)stgguf::convert(paths, out, {Target::preserve}); });
    std::swap(paths[0], paths[1]);
    test::rejects(run);
    std::swap(paths[0], paths[1]);
    auto modified = test::fs::last_write_time(paths[0]);
    test::fs::last_write_time(paths[0], modified + std::chrono::seconds(5));
    test::rejects(run);
    test::fs::last_write_time(paths[0], modified);
    const auto input = test::read_file(paths[0]);
    auto edited = input;
    edited[10] = 'X';
    test::write_file(paths[0], edited);
    test::fs::last_write_time(paths[0], modified);
    test::rejects(run);
    test::write_file(paths[0], input);
    test::fs::last_write_time(paths[0], modified);

    for (auto i : {std::size_t{0}, journal.size() / 2, journal.size() - 1}) {
        auto bad = journal;
        bad[i] ^= 1;
        test::write_file(ckpt, bad);
        test::rejects(run);
    }
    test::write_file(ckpt, journal);
    for (auto i : {std::size_t{0}, payload.size() - 32, payload.size() - 1}) {
        auto bad = payload;
        bad[i] ^= 1;
        test::write_file(part, bad);
        test::rejects(run);
    }
    test::write_file(part, payload.substr(0, payload.size() - 1));
    test::rejects(run);
    test::check(test::read_file(out) == "old" && test::read_file(manifest) == "previous");
    test::write_file(part, payload);
    auto done = stgguf::convert(paths, out, {Target::f16});
    test::check(done.complete && done.resumed_tensors == 2);
    test::check(test::read_file(out).starts_with(payload) && test::read_file(manifest) != "previous");
}
