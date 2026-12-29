// SPDX-License-Identifier: MIT
#include "test.hpp"

#include <iostream>

namespace tests {
template<class Codec>
Bytes roundtrip(const Bytes& data, Codec codec) {
    auto frame = codec.encode(data);
    CHECK(frame.size() <= data.size() + 10);
    CHECK(Codec::decode(frame, data.size()) == data);
    if (!data.empty()) CHECK(!Codec::decode(frame, data.size() - 1));
    return frame;
}

template<class Codec>
void basics(Codec codec) {
    CHECK(roundtrip({}, codec).size() == 10);
    for (std::size_t size : {1u, 2u, 257u, 1000000u}) {
        const auto frame = roundtrip(Bytes(size, 255), codec);
        CHECK(frame.size() == 11 && frame[1] == 0x1f);
    }
    for (unsigned size = 2; size < 48; ++size)
        roundtrip(samples::uniform(size), codec);
    CHECK(roundtrip(samples::uniform(65536), codec)[1] == 0x10);
    for (auto generate : {samples::zipf, samples::dominant, samples::text, samples::weights}) {
        const auto frame = roundtrip(generate(65536), codec);
        CHECK(frame[1] != 0x10 && frame[1] != 0x1f);
    }
    for (unsigned bad : {0u, 13u, 255u}) {
        bool threw = false;
        try { (void)Codec{bad}; }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
}

void roundtrips() {
    basics(HuffmanCodec{});
    basics(TansCodec{});
    // Long runs in either symbol order exercise zero-bit tANS transitions.
    for (auto rare : {0, 255}) {
        Bytes run(100000, 128);
        run[50000] = static_cast<std::uint8_t>(rare);
        CHECK(roundtrip(run, TansCodec{12}).size() < 128);
    }

    // Include every table width, impossible alphabets (raw fallback), the
    // list/bitmap boundary, and all 256 symbols with a compressible tail.
    std::mt19937 random(17);
    for (unsigned width = 1; width <= 12; ++width) {
        for (unsigned count : {2u, 3u, 4u, 8u, 16u, 31u, 32u, 33u, 64u, 128u, 255u, 256u}) {
            Bytes data(4096, 0);
            for (unsigned i = 0; i < 3 * count; ++i)
                data[i] = static_cast<std::uint8_t>(i % count);
            std::shuffle(data.begin(), data.end(), random);
            const auto h = roundtrip(data, HuffmanCodec{width});
            const auto t = roundtrip(data, TansCodec{width});
            const bool compressible = count <= (1u << width);
            if (!compressible) CHECK(h[1] == 0x10 && t[1] == 0x10);
            // A full eight-bit alphabet in eight bits cannot save space.
            else if (count < 256 || width > 8)
                CHECK(h[1] == 0x10 + width && t[1] == 0x10 + width);
        }
    }

    for (unsigned trial = 0; trial < 160; ++trial) {
        const unsigned count = 2u + static_cast<unsigned>(random() % 255);
        Bytes data(1 + random() % 8192);
        for (auto& s : data) s = static_cast<std::uint8_t>(random() % count);
        roundtrip(data, HuffmanCodec{1u + static_cast<unsigned>(random() % 12)});
        roundtrip(data, TansCodec{1u + static_cast<unsigned>(random() % 12)});
    }
}

unsigned field(const Bytes& frame, std::size_t& pos, unsigned width) {
    unsigned value = 0;
    for (unsigned i = 0; i < width; ++i) {
        CHECK(pos > 0);
        --pos;
        value = (value << 1) | ((frame[pos / 8] >> (pos % 8)) & 1u);
    }
    return value;
}

void models() {
    CHECK(HuffmanCodec{3}.encode(sample) == huffman_v1);
    CHECK(TansCodec{4}.encode(sample) == tans_v1);
    CHECK(HuffmanCodec::decode(huffman_v1) == sample);
    CHECK(TansCodec::decode(tans_v1) == sample);

    // An unconstrained Huffman tree for this distribution exceeds 12 bits.
    Bytes fibonacci;
    unsigned a = 1, b = 1;
    for (unsigned i = 0; i < 20; ++i) {
        fibonacci.insert(fibonacci.end(), a, static_cast<std::uint8_t>(i));
        const unsigned next = a + b;
        a = b;
        b = next;
    }
    for (unsigned cap = 5; cap <= 12; ++cap) {
        const auto frame = roundtrip(fibonacci, HuffmanCodec{cap});
        CHECK(frame[1] == 0x10 + cap);
        auto pos = marker(frame);
        unsigned kraft = 0;
        unsigned previous = cap;
        for (unsigned i = 0; i < 20; ++i) {
            const auto length = field(frame, pos, 4);
            CHECK(length >= 1 && length <= previous);
            if (i == 0) CHECK(length == cap);
            kraft += 1u << (cap - length);
            previous = length;
        }
        CHECK(kraft == (1u << cap));
    }

    // Already normalized counts must be represented exactly. Exercise
    // non-power-of-two frequencies and the inferred last frequency.
    const std::array<unsigned, 6> counts{1, 13, 77, 128, 256, 549};
    Bytes data;
    for (unsigned i = 0; i < counts.size(); ++i)
        data.insert(data.end(), counts[i], static_cast<std::uint8_t>(i));
    const auto frame = roundtrip(data, TansCodec{10});
    CHECK(frame[1] == 0x1a);
    auto pos = marker(frame);
    unsigned left = 1024;
    for (unsigned i = 0; i + 1 < counts.size(); ++i) {
        const unsigned f = field(frame, pos, 10);
        CHECK(f == counts[i]);
        left -= f;
    }
    CHECK(left == counts.back());
}

void entropy() {
    for (auto generate : {samples::zipf, samples::weights, samples::dominant}) {
        const auto data = generate(samples::mib);
        const double h = samples::entropy(data);
        const auto huff_rate = samples::rate(roundtrip(data, HuffmanCodec{}), data);
        for (auto log : {10u, 11u}) {
            const auto rate = samples::rate(roundtrip(data, TansCodec{log}), data);
            std::cout << "H=" << h << " Huffman=" << huff_rate << " tANS(" << log
                      << ")=" << rate << " excess=" << 100 * (rate / h - 1) << "%\n";
            CHECK(std::abs(rate / h - 1.0) < 0.015);
            if (generate == samples::dominant) CHECK(rate < huff_rate);
        }
    }
}
} // namespace tests

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::string_view suite(argv[1]);
        if (suite == "roundtrip") tests::roundtrips();
        else if (suite == "models") tests::models();
        else if (suite == "entropy") tests::entropy();
        else if (suite == "malformed") tests::malformed();
        else if (suite == "fuzz") tests::fuzz();
        else throw std::runtime_error("unknown suite");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
