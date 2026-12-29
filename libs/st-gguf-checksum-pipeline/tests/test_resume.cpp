#include "support.hpp"

int main() {
    using stgguf::Target;
    test::Dir dir("resume");
    auto paths = test::archive(dir);
    auto out = dir / "resumed";
    auto ckpt = dir / "resumed.convert.ckpt";
    auto part = dir / "resumed.part";
    auto ledger = dir / "resumed.ndjson";
    for (auto t : {Target::preserve, Target::f16, Target::q8_0, Target::mxfp8}) {
        auto stats = stgguf::convert(paths, dir / "full", {t});
        test::check(stats.complete && stats.written_tensors == 6 && stats.resumed_tensors == 0);
        const auto expected = test::read_file(dir / "full");
        const auto manifest = test::read_file(dir / "full.ndjson");
        test::fs::remove(out);
        test::fs::remove(ledger);
        for (std::uint64_t stop : {0u, 2u, 3u, 5u}) {
            auto partial = stgguf::convert(paths, out, {t, stop});
            test::check(!partial.complete && partial.resumed_tensors + partial.written_tensors == stop);
            test::check(test::fs::exists(ckpt) && test::fs::exists(part));
            test::check(!test::fs::exists(out) && !test::fs::exists(ledger));
            test::check(expected.starts_with(test::read_file(part)));
            test::write_file(part, test::read_file(part) + "incomplete payload");
            test::write_file(ckpt, test::read_file(ckpt) + "torn");
            test::write_file(dir / "resumed.ndjson.part", "incomplete row");
        }
        auto done = stgguf::convert(paths, out, {t});
        test::check(done.complete && done.resumed_tensors == 5 && done.written_tensors == 1);
        test::check(done.source_bytes == 3 && done.output_bytes == 3);
        test::check(!test::fs::exists(ckpt) && !test::fs::exists(part));
        test::check(test::read_file(out) == expected && test::read_file(ledger) == manifest);

        // Simulate an interruption after the final payload rename but before the ledger rename.
        auto all = stgguf::convert(paths, out, {t, 6});
        test::check(!all.complete && all.written_tensors == 6);
        test::fs::remove(out);
        test::fs::rename(part, out);
        test::write_file(ledger, "old ledger");
        test::fs::remove(dir / "resumed.ndjson.part");
        auto recovered = stgguf::convert(paths, out, {t});
        test::check(recovered.complete && recovered.resumed_tensors == 6 && !recovered.source_bytes);
        test::check(!test::fs::exists(ckpt) && test::read_file(out) == expected);
        test::check(test::read_file(ledger) == manifest);
    }
}
