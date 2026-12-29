#include "gguf/repack.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

namespace {

using namespace gguf;
using Clock = std::chrono::steady_clock;

constexpr unsigned layers = 16;
constexpr std::uint64_t vocab = 8192;
constexpr int parse_rounds = 100;
constexpr int copy_rounds = 3;

void generate(Output& file) {
    std::vector<Tensor> tensors;
    std::uint64_t end = 0;
    auto add = [&](std::string_view name, std::uint32_t type, std::uint64_t x, std::uint64_t y) {
        const std::array shape{x, y};
        const auto& t = tensors.emplace_back(name, shape, type, end);
        end = aligned(end + t.payload_bytes(), 32);
    };
    add("ext.token_embd.weight", 1, 2048, vocab);
    add("ext.lookup.weight", 0, 256, vocab);
    for (unsigned i = 0; i < layers; ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        for (auto part : {"attn_q", "attn_k", "attn_v", "attn_output"})
            add(prefix + part + ".weight", 12, 1024, 1024);
        add(prefix + "ffn_gate.weight", 12, 1024, 2816);
        add(prefix + "ffn_up.weight", 12, 1024, 2816);
        add(prefix + "ffn_down.weight", 14, 2816, 1024);
        add(prefix + "attn_norm.weight", 0, 1024, 1);
    }
    add("output.weight", 12, 1024, vocab);

    Encoder w(file);
    w.header(tensors.size(), 5);
    w.key("general.name", Type::string);
    w.string("strip-bench");
    w.key("general.alignment", Type::u32);
    w.scalar<std::uint32_t>(32);
    w.key("model.block_count", Type::u32);
    w.scalar<std::uint32_t>(layers);
    w.key("tokenizer.tokens", Type::array);
    w.array(Type::string, vocab);
    for (std::uint64_t i = 0; i < vocab; ++i) w.string("tok_" + std::to_string(i));
    w.key("tokenizer.scores", Type::array);
    w.array(Type::f32, vocab);
    for (std::uint64_t i = 0; i < vocab; ++i) w.scalar(-float(i) / 1000.0f);
    for (const auto& t : tensors) w.tensor(t);
    w.pad_to(32);

    std::vector<std::byte> payload(1024 * 1024);
    std::uint32_t seed = 42;
    for (auto& byte : payload) {
        seed = seed * 1664525u + 1013904223u;
        byte = static_cast<std::byte>(seed >> 24);
    }
    for (std::uint64_t left = end; left;) {
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(left, payload.size()));
        w.bytes(std::span(payload).first(n));
        left -= n;
    }
}

void run() {
    const auto src = "strip-bench-input.gguf";
    const auto dst = "strip-bench-output.gguf";
    FileOutput fixture(src);
    generate(fixture);
    fixture.close();
    FileInput input(src);
    StripFilter filter;
    filter.add_prefix("ext.");
    Repacker worker;
    const Options options{4096};
    const auto expected = dry_run(input, filter, options);
    {
        FileOutput result(dst);
        worker.repack(input, result, filter, options);
        result.close();
        worker.verify(input, FileInput(dst), filter, options);
    }

    const auto parse_start = Clock::now();
    for (int i = 0; i < parse_rounds; ++i) {
        const auto header = inspect(input);
        if (header.tensor_count != expected.kept_tensors + expected.stripped_tensors)
            throw Error("inconsistent tensor count");
    }
    const auto parse_elapsed = Clock::now() - parse_start;
    const auto parse_us = std::chrono::duration<double, std::micro>(parse_elapsed).count() / parse_rounds;

    double seconds = 0;
    for (int i = 0; i < copy_rounds; ++i) {
        const auto start = Clock::now();
        FileOutput result(dst);
        const auto report = worker.repack(input, result, filter, options);
        result.close();
        seconds += std::chrono::duration<double>(Clock::now() - start).count();
        if (report.bytes_after != expected.bytes_after) throw Error("size mismatch");
    }

    std::cout << "kept_tensors=" << expected.kept_tensors
              << " stripped_tensors=" << expected.stripped_tensors
              << " bytes_before=" << expected.bytes_before
              << " bytes_after=" << expected.bytes_after
              << " saved_ratio=" << expected.saved_ratio << '\n'
              << std::fixed << std::setprecision(3)
              << "metadata_parse_us=" << parse_us << " rounds=" << parse_rounds << '\n'
              << "streaming_repack_GB/s=" << double(expected.bytes_after) * copy_rounds / seconds / 1e9
              << " rounds=" << copy_rounds << '\n';
}

} // namespace

int main() {
    try {
        run();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
