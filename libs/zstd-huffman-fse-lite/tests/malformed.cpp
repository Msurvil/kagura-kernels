// SPDX-License-Identifier: MIT
#include "test.hpp"

#include <chrono>
#include <iostream>

namespace tests {
namespace {

// Recompute the checksum to exercise structural checks independently.
void reseal(Bytes& frame) {
    CHECK(frame.size() >= 4);
    const auto end = frame.size() - 4;
    std::uint32_t hash = 2166136261u;
    for (std::size_t i = 0; i < end; ++i) hash = (hash ^ frame[i]) * 16777619u;
    for (unsigned i = 0; i < 4; ++i)
        frame[end + i] = static_cast<std::uint8_t>(hash >> (i * 8));
}

void reject(Bytes frame) {
    reseal(frame);
    CHECK(!HuffmanCodec::decode(frame));
    CHECK(!TansCodec::decode(frame));
}

void overwrite(Bytes& frame, unsigned skip, unsigned width, unsigned value) {
    const auto low = marker(frame) - skip - width;
    for (unsigned i = 0; i < width; ++i) {
        const auto pos = low + i;
        const unsigned mask = 1u << (pos % 8);
        auto& byte = frame.at(pos / 8);
        byte = static_cast<std::uint8_t>((byte & ~mask) | (((value >> i) & 1u) ? mask : 0));
    }
}

template<class Codec>
void damage(Codec codec) {
    for (const auto& data : {Bytes{}, Bytes(1000, 42), samples::uniform(256),
                             samples::weights(1024), sample}) {
        const auto frame = codec.encode(data);
        for (std::size_t end = 0; end < frame.size(); ++end) {
            CHECK(!Codec::decode(zhl::ByteView(frame).first(end)));
            auto flipped = frame;
            flipped[end] ^= 0x01;
            CHECK(!Codec::decode(flipped));
        }
        auto extra = frame;
        extra.push_back(0);
        CHECK(!Codec::decode(extra));
        auto wrong_size = frame;
        wrong_size[5] = 0xff;
        reject(wrong_size);
    }

    auto constant = codec.encode(Bytes(1000, 7));
    constant.insert(constant.begin() + 6, 7);
    reject(constant);
    auto raw = codec.encode(samples::uniform(128));
    raw[2] = 129;
    reject(raw);

    auto dense = codec.encode(samples::weights(2048));
    CHECK(dense[6] >= 31);
    dense[7] ^= 1;
    reject(dense); // wrong bitmap population
}

template<class Codec>
unsigned mutate(Codec codec, std::mt19937& random) {
    const std::array<Bytes, 8> seeds{
        codec.encode({}), codec.encode(Bytes(256, 42)), codec.encode(samples::uniform(64)),
        codec.encode(sample), codec.encode(samples::weights(1024)),
        codec.encode(samples::zipf(512)), codec.encode(samples::dominant(1024)),
        codec.encode(samples::text(768))};
    unsigned rejected = 0;
    for (unsigned i = 0; i < 5000; ++i) {
        const auto& seed = seeds[random() % seeds.size()];
        auto bytes = seed;
        const bool repair = i % 10 >= 2;
        const auto index = random() % (bytes.size() - (repair ? 4 : 0));
        const auto bit = static_cast<std::uint8_t>(1u << (random() % 8));
        const auto at = bytes.begin() + static_cast<Bytes::difference_type>(index);
        switch (i % 10) {
        case 0: bytes.resize(index); break;
        case 1: bytes[index] ^= bit; break;
        case 2: bytes.erase(at); break;
        case 3: bytes.insert(at, bit); break;
        case 4: bytes[random() % 6] ^= bit; break;
        case 5: bytes[bytes.size() > 10 ? 6 : 1] ^= bit; break;
        case 6: bytes[bytes.size() - 5] ^= bit; break;
        case 7: bytes[index] ^= static_cast<std::uint8_t>(1 + random() % 255); break;
        case 8:
            for (unsigned j = 0; j < 8; ++j)
                bytes[random() % (bytes.size() - 4)] ^= static_cast<std::uint8_t>(random());
            break;
        case 9: bytes[bytes.size() / 2] ^= bit; break;
        }
        // A resealed mutation may be a valid alternate message. Ordinary
        // truncations and single bit flips must always be rejected.
        if (repair) reseal(bytes);
        CHECK(bytes != seed);
        const auto result = Codec::decode(bytes, 2048);
        if (!result) ++rejected;
        else {
            CHECK(repair);
            CHECK(result->size() <= 2048);
        }
    }
    return rejected;
}
} // namespace

void malformed() {
    damage(HuffmanCodec{});
    damage(TansCodec{});
    CHECK(!TansCodec::decode(huffman_v1));
    CHECK(!HuffmanCodec::decode(tans_v1));

    for (const auto& fixture : {huffman_v1, tans_v1}) {
        for (auto bad_mode : {0x00, 0x1d, 0x1e, 0x24, 0x11}) {
            auto frame = fixture;
            frame[1] = static_cast<std::uint8_t>(bad_mode);
            reject(frame);
        }
        auto frame = fixture;
        frame[7] = frame[8]; // duplicate symbol
        reject(frame);
        frame = fixture;
        frame.at(frame.size() - 5) = 0; // no marker
        reject(frame);
        frame = fixture;
        frame.erase(frame.begin() + 10); // insufficient bits
        reject(frame);
        frame = fixture;
        frame.insert(frame.begin() + 10, 0); // unused bits
        reject(frame);
        frame = fixture;
        frame[2] = 14; // premature end
        reject(frame);
    }

    for (auto length : {0u, 1u, 3u, 4u, 15u}) {
        auto frame = huffman_v1;
        overwrite(frame, 0, 4, length); // invalid length or Kraft sum
        reject(frame);
    }
    for (auto count : {0u, 13u, 14u, 15u}) {
        auto frame = tans_v1;
        overwrite(frame, 0, 4, count); // zero or no space for the last symbol
        reject(frame);
    }
    auto frame = tans_v1;
    frame[10] ^= 1; // incorrect terminal state
    reject(frame);
}

void fuzz() {
    const auto start = std::chrono::steady_clock::now();
    std::mt19937 random(2222);
    const auto h = mutate(HuffmanCodec{}, random);
    const auto t = mutate(TansCodec{}, random);
    const auto time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    std::cout << "10000 mutations, " << h + t << " rejected, " << time.count() << " s\n";
}
} // namespace tests
