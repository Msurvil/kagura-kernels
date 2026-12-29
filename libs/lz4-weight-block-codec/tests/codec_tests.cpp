// SPDX-License-Identifier: MIT
#include <lz4_weight/codec.hpp>

#include "../bench/weights.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace lz4_weight;
using Buffer = std::vector<std::uint8_t>;

#define CHECK(condition) do { if (!(condition)) { \
    std::cerr << "Check failed at line " << __LINE__ << " - " #condition "\n"; \
    std::exit(EXIT_FAILURE); \
} } while (false)

std::vector<std::uint32_t> scratch(hash_entries, 0xdeadbeefu);

Buffer random_bytes(std::size_t n, std::mt19937& rng) {
    Buffer data(n);
    for (auto& byte : data) byte = static_cast<std::uint8_t>(rng());
    return data;
}

Buffer encode(Input raw) {
    Buffer packed(compress_bound(raw.size()));
    const auto result = compress_block(raw, packed, scratch);
    CHECK(result && result.bytes_written > 0 && result.bytes_written <= packed.size());
    packed.resize(result.bytes_written);
    return packed;
}

void verify(Input packed, Input raw) {
    Buffer decoded(raw.size());
    const auto result = decompress_block(packed, decoded);
    CHECK(result && result.bytes_written == raw.size());
    CHECK(std::equal(decoded.begin(), decoded.end(), raw.begin()));
}

void round_trip(const Buffer& raw) {
    const auto packed = encode(raw);
    verify(packed, raw);
    Buffer exact(packed.size());
    const auto result = compress_block(raw, exact, scratch);
    CHECK(result && result.bytes_written == packed.size() && exact == packed);
    CHECK(compress_block(raw, Bytes(exact).first(exact.size() - 1), scratch).error ==
          ErrorCode::output_too_small);
    if (!raw.empty()) {
        Buffer short_dst(raw.size() - 1);
        CHECK(decompress_block(packed, short_dst).error == ErrorCode::output_too_small);
    }
}

void block() {
    CHECK(compress_bound(max_input_size) > max_input_size);
    CHECK(compress_bound(max_input_size + 1) == 0);
    CHECK(slab_bound(max_input_size + 1) == 0);
    CHECK(encode({}) == Buffer{0});
    CHECK(encode(Buffer{42}) == Buffer({0x10, 42}));
    verify(Buffer{0x50, 'h', 'e', 'l', 'l', 'o'}, Buffer{'h', 'e', 'l', 'l', 'o'});

    // Earliest legal independent match, followed by the minimum literal tail.
    const Buffer repeated{0x13, 'a', 1, 0, 0x50, 'a', 'a', 'a', 'a', 'a'};
    verify(repeated, Buffer(13, 'a'));
    CHECK(encode(Buffer(13, 'a')) == repeated);

    // Match length 19 + 255, with mandatory zero terminator and overlap.
    Buffer alternating(276);
    for (std::size_t i = 0; i < alternating.size(); ++i) alternating[i] = (i % 2) ? 'y' : 'x';
    alternating.insert(alternating.end(), {1, 2, 3, 4, 5});
    const Buffer long_match{0x2f, 'x', 'y', 2, 0, 255, 0, 0x50, 1, 2, 3, 4, 5};
    verify(long_match, alternating);
    CHECK(encode(alternating) == long_match);

    // Exercise both sides of each short-copy and extension boundary. Build
    // expected output byte by byte, including matches longer than the offset.
    for (std::uint8_t distance = 1; distance <= 14; ++distance) {
        for (unsigned length : {4u, 5u, 7u, 8u, 9u, 18u, 19u, 20u, 273u, 274u, 275u}) {
            Buffer block_bytes{static_cast<std::uint8_t>(0xe0u | std::min(15u, length - 4))};
            Buffer decoded;
            for (std::uint8_t i = 0; i < 14; ++i) decoded.push_back(i);
            block_bytes.insert(block_bytes.end(), decoded.begin(), decoded.end());
            block_bytes.insert(block_bytes.end(), {distance, 0});
            if (length >= 274) block_bytes.push_back(255);
            if (length >= 19)
                block_bytes.push_back(static_cast<std::uint8_t>((length - 19) % 255));
            for (unsigned i = 0; i < length; ++i)
                decoded.push_back(decoded[decoded.size() - distance]);
            block_bytes.insert(block_bytes.end(), {0x80, 1, 2, 3, 4, 5, 6, 7, 8});
            decoded.insert(decoded.end(), {1, 2, 3, 4, 5, 6, 7, 8});
            verify(block_bytes, decoded);
        }
    }

    // A 65,535-byte literal run and maximum little-endian offset.
    Buffer far{0xf3};
    far.insert(far.end(), (65535 - 15) / 255, 255);
    far.push_back((65535 - 15) % 255);
    std::mt19937 rng(42);
    auto expected = random_bytes(65535, rng);
    far.insert(far.end(), expected.begin(), expected.end());
    far.insert(far.end(), {255, 255, 0x50, 1, 2, 3, 4, 5});
    for (std::size_t i = 0; i < 7; ++i) expected.push_back(expected[i]);
    expected.insert(expected.end(), {1, 2, 3, 4, 5});
    verify(far, expected);

    for (std::size_t n = 0; n <= 540; ++n) {
        round_trip(random_bytes(n, rng));
        round_trip(Buffer(n, 0xee));
    }
    round_trip(random_bytes(1u << 20, rng));
    const Buffer zeros(1u << 20, 0);
    round_trip(zeros);
    CHECK(encode(zeros).size() < zeros.size() / 200);
    for (const auto period : {3u, 7u, 8u, 15u, 32u, 257u, 4095u}) {
        auto data = random_bytes(70000, rng);
        for (std::size_t i = period; i < data.size(); ++i) data[i] = data[i % period];
        round_trip(data);
    }
}

void malformed() {
    const auto reject = [](const Buffer& input, ErrorCode expected, std::size_t cap = 64) {
        Buffer output(cap, 0xa5);
        const auto result = decompress_block(input, output);
        CHECK(!result && result.error == expected && result.bytes_written == 0);
    };
    reject({}, ErrorCode::invalid_block);
    reject({0x20, 0x42}, ErrorCode::truncated_literals);
    reject({0xf0, 0xff}, ErrorCode::truncated_length);
    reject({0xf0, 0xff, 0}, ErrorCode::truncated_literals);
    reject({0x10, 'x', 1}, ErrorCode::truncated_offset);
    reject({0, 1, 0}, ErrorCode::invalid_offset);
    reject({0x10, 'x', 0, 0}, ErrorCode::invalid_offset);
    reject({0x10, 'x', 2, 0}, ErrorCode::invalid_offset);
    reject({0x10, 'x', 0, 1}, ErrorCode::invalid_offset);
    reject({0x1f, 'x', 1, 0}, ErrorCode::truncated_length);
    reject({0x1f, 'x', 1, 0, 0xff}, ErrorCode::truncated_length);
    reject({0x10, 'a'}, ErrorCode::output_too_small, 0);
    reject({0x1f, 'x', 1, 0, 255, 0}, ErrorCode::output_too_small);
    reject({0x13, 'x', 1, 0}, ErrorCode::invalid_block);
    reject({0x14, 'x', 1, 0, 0x40, 1, 2, 3, 4}, ErrorCode::invalid_block);
    reject({0x10, 'x', 1, 0, 0x50, 1, 2, 3, 4, 5}, ErrorCode::invalid_block);
    Buffer dst(20);
    CHECK(compress_block({}, dst, HashTable(scratch).first(hash_entries - 1)).error ==
          ErrorCode::scratch_too_small);
}

void shuffle() {
    std::cout << "AVX2 available = " << avx2_available() << '\n';
    std::mt19937 rng(43);
    for (const auto w : {2u, 4u}) {
        const auto split = w == 2 ? byte_shuffle_2 : byte_shuffle_4;
        const auto merge = w == 2 ? byte_unshuffle_2 : byte_unshuffle_4;
        for (std::size_t n = 0; n <= 260; ++n) {
            const auto bytes = w * n;
            const auto input = random_bytes(bytes + 1, rng);
            const auto src = Input(input).subspan(1);
            Buffer reference(bytes);
            for (std::size_t i = 0; i < bytes; ++i) reference[(i % w) * n + i / w] = src[i];
            for (const auto backend : {Backend::Scalar, Backend::Auto, Backend::AVX2}) {
                Buffer planes(bytes + 3, 0xa5);
                Buffer restored(bytes + 5, 0x5a);
                auto planar = Bytes(planes).subspan(3);
                auto packed = Bytes(restored).subspan(5);
                if (backend == Backend::AVX2 && !avx2_available()) {
                    CHECK(split(src, planar, backend) == ErrorCode::unsupported_backend);
                    CHECK(merge(src, packed, backend) == ErrorCode::unsupported_backend);
                    continue;
                }
                CHECK(split(src, planar, backend) == ErrorCode::ok);
                CHECK(std::equal(reference.begin(), reference.end(), planar.begin()));
                CHECK(merge(planar, packed, backend) == ErrorCode::ok);
                CHECK(std::equal(src.begin(), src.end(), packed.begin()));
                CHECK(planes[2] == 0xa5 && restored[4] == 0x5a);
            }
        }
    }
    Buffer data(8), short_dst(7);
    CHECK(byte_shuffle(data, short_dst, 0) == ErrorCode::invalid_width);
    CHECK(byte_unshuffle(data, short_dst, 3) == ErrorCode::invalid_width);
    CHECK(byte_shuffle_2(data, short_dst) == ErrorCode::output_too_small);
    CHECK(byte_unshuffle_4(data, short_dst) == ErrorCode::output_too_small);
    CHECK(byte_shuffle_4(short_dst, data) == ErrorCode::incomplete_element);
    CHECK(byte_unshuffle_2(short_dst, data) == ErrorCode::incomplete_element);
}

// Independent bitwise CRC-32C for checking the frame and constructing invalid payloads.
void set_crc(Buffer& frame) {
    std::uint32_t crc = 0xffffffffu;
    for (std::size_t i = 0; i < frame.size(); ++i) {
        if (i >= 10 && i < 14) continue;
        crc ^= frame[i];
        for (int bit = 0; bit < 8; ++bit) {
            const bool low = (crc & 1) != 0;
            crc >>= 1;
            if (low) crc ^= 0x82f63b78u;
        }
    }
    for (unsigned i = 0; i < 4; ++i) frame[10 + i] = static_cast<std::uint8_t>(~crc >> (8 * i));
}

Buffer make_slab(Input raw, SlabOptions options) {
    Buffer frame(slab_bound(raw.size()));
    Buffer temp(options.shuffle ? raw.size() : 0);
    const auto result = compress_slab(raw, frame, scratch, options, temp);
    CHECK(result && result.bytes_written > slab_header_size);
    frame.resize(result.bytes_written);
    Buffer expected = frame;
    set_crc(expected);
    CHECK(expected == frame);
    CHECK(frame[8] == options.width && frame[9] == options.shuffle);
    Buffer restored(raw.size() + 1, 0x5a);
    const auto decoded = decompress_slab(frame, restored, temp, Backend::Scalar);
    CHECK(decoded && decoded.bytes_written == raw.size());
    CHECK(std::equal(raw.begin(), raw.end(), restored.begin()) && restored.back() == 0x5a);
    return frame;
}

void slab() {
    std::mt19937 rng(44);
    const auto raw = random_bytes(260, rng);
    for (const auto options : {SlabOptions{1, false}, SlabOptions{2, false},
                               SlabOptions{4, false}, SlabOptions{2, true}, SlabOptions{4, true}}) {
        make_slab({}, options);
        make_slab(raw, options);
        make_slab(Buffer(1024, 7), options);
    }
    make_slab(Buffer{8}, {});
    const auto frame = make_slab(raw, {4, true});
    const Buffer header{'L', '4', 'W', '1', 4, 1, 0, 0, 4, 1};
    CHECK(std::equal(header.begin(), header.end(), frame.begin()));
    Buffer dst(raw.size(), 0xa5), temp(raw.size(), 0x5a);
    for (std::size_t i = 0; i < frame.size(); ++i) {
        auto bad = frame;
        bad[i] ^= 1;
        const auto result = decompress_slab(bad, dst, temp);
        CHECK(!result);
        if (i >= 9) CHECK(result.error == ErrorCode::checksum_mismatch);
    }
    for (std::size_t i = 0; i < frame.size(); ++i)
        CHECK(!decompress_slab(Input(frame).first(i), dst, temp));
    CHECK(dst == Buffer(raw.size(), 0xa5) && temp == Buffer(raw.size(), 0x5a));

    auto bad = frame;
    bad.push_back(0);
    CHECK(decompress_slab(bad, dst, temp).error == ErrorCode::checksum_mismatch);
    bad = frame;
    bad[9] = 2;
    CHECK(decompress_slab(bad, dst, temp).error == ErrorCode::invalid_header);
    bad = frame;
    bad[4] += 4;
    set_crc(bad);
    Buffer larger(raw.size() + 4), temp2(larger.size());
    CHECK(decompress_slab(bad, larger, temp2).error == ErrorCode::size_mismatch);
    bad = frame;
    bad.resize(14);
    bad.insert(bad.end(), {0, 0, 0});
    set_crc(bad);
    CHECK(decompress_slab(bad, dst, temp).error == ErrorCode::invalid_offset);
    CHECK(decompress_slab(frame, dst).error == ErrorCode::scratch_too_small);
    CHECK(decompress_slab(frame, Bytes(dst).first(259), temp).error == ErrorCode::output_too_small);
    CHECK(compress_slab(raw, dst, scratch, {1, true}, temp).error == ErrorCode::invalid_width);
    CHECK(compress_slab(raw, dst, scratch, {0, false}).error == ErrorCode::invalid_width);
    CHECK(compress_slab(Input(raw).first(3), dst, scratch, {2, true}, temp).error ==
          ErrorCode::incomplete_element);
    CHECK(compress_slab(raw, dst, scratch, {2, true}).error == ErrorCode::scratch_too_small);
    CHECK(compress_slab(raw, {}, scratch).error == ErrorCode::output_too_small);
    CHECK(compress_slab(raw, Bytes(dst).first(14), scratch).error == ErrorCode::output_too_small);
}

void fuzz() {
    const auto start = std::chrono::steady_clock::now();
    std::mt19937 rng(45);
    std::vector<Buffer> corpus;
    for (unsigned i = 0; i < 128; ++i) {
        const auto n = 1 + rng() % 1024;
        auto data = random_bytes(n, rng);
        if (i % 3 != 0) {
            const auto period = 1 + rng() % 64;
            for (auto j = period; j < n; ++j) data[j] = data[j % period];
            if (i % 3 == 1)
                for (std::size_t j = 0; j < n; j += 43)
                    data[j] = static_cast<std::uint8_t>(rng());
        }
        corpus.push_back(encode(data));
    }
    unsigned rejected = 0;
    constexpr unsigned iterations = 20000;
    for (unsigned i = 0; i < iterations; ++i) {
        const auto& seed = corpus[rng() % corpus.size()];
        auto mutated = seed;
        const auto index = rng() % mutated.size();
        switch (i % 8) {
        case 0: mutated[index] ^= static_cast<std::uint8_t>(1u << (rng() % 8)); break;
        case 1: mutated.resize(index); break;
        case 2: mutated.insert(mutated.end(), 1 + rng() % 16, 0xff); break;
        case 3: mutated[index] = 0; break;
        case 4: mutated[0] = 0xff; break;
        case 5: mutated.erase(mutated.begin() + static_cast<std::ptrdiff_t>(index)); break;
        case 6: std::fill_n(mutated.data(), index + 1, 0xff); break;
        case 7:
            for (int j = 0; j < 4; ++j)
                mutated[rng() % mutated.size()] = static_cast<std::uint8_t>(rng());
            break;
        }
        if (mutated == seed) mutated[index] ^= 0x80;
        // Exact allocations expose one-byte overruns to ASan, including after truncation.
        const Buffer input(mutated);
        const auto cap = i % 3 == 0 ? 1024u : rng() % 1152;
        Buffer output(cap, 0xa5);
        const auto result = decompress_block(input, output);
        if (result) {
            CHECK(result.bytes_written <= cap);
            CHECK(std::all_of(output.begin() + static_cast<std::ptrdiff_t>(result.bytes_written),
                              output.end(), [](auto b) { return b == 0xa5; }));
            // Some mutations are valid blocks. Check them at the exact output capacity.
            verify(input, Input(output).first(result.bytes_written));
        } else {
            CHECK(result.bytes_written == 0);
            ++rejected;
        }
    }
    CHECK(rejected > iterations / 2 && rejected < iterations);
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    std::cout << iterations << " mutations, " << rejected << " rejected, "
              << seconds.count() << " seconds\n";
}

void ratio() {
    using samples::Format;
    for (const auto format : {Format::BF16, Format::FP16, Format::FP32}) {
        const auto raw = samples::weights(format, 1u << 20);
        const auto w = samples::width(format);
        const auto plain = encode(raw);
        verify(plain, raw);
        Buffer planes(raw.size()), restored(raw.size());
        CHECK(byte_shuffle(raw, planes, w) == ErrorCode::ok);
        const auto packed = encode(planes);
        verify(packed, planes);
        CHECK(byte_unshuffle(planes, restored, w) == ErrorCode::ok && restored == raw);
        const auto frame = make_slab(raw, {static_cast<std::uint8_t>(w), true});
        CHECK(frame.size() == slab_header_size + packed.size());
        std::cout << (format == Format::BF16 ? "BF16" : format == Format::FP16 ? "FP16" : "FP32")
                  << " raw LZ4 " << plain.size() << " B, shuffled " << packed.size() << " B\n";
        if (format != Format::FP16) CHECK(frame.size() * 100 < plain.size() * 95);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return EXIT_FAILURE;
    const std::string_view name(argv[1]);
    if (name == "block") block();
    else if (name == "malformed") malformed();
    else if (name == "shuffle") shuffle();
    else if (name == "slab") slab();
    else if (name == "fuzz") fuzz();
    else if (name == "ratio") ratio();
    else return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
