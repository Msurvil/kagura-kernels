#include "cases.hpp"
#include "../src/detail.hpp"

#include <algorithm>
#include <cstring>
#include <string_view>

namespace {

using namespace mla;
constexpr float fp4_values[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// Arithmetic definition independent of the production bit manipulations.
float fp8_value(int magnitude) {
    if (magnitude < 8) return magnitude / 512.0f;
    return std::ldexp(1.0f + (magnitude % 8) / 8.0f, magnitude / 8 - 7);
}

bool identical(float x, float y) {
    return std::bit_cast<unsigned>(x) == std::bit_cast<unsigned>(y);
}

void layout() {
    CHECK(alignof(Row) == 16 && alignof(Slot) == 16);
    CHECK(sizeof(Row) == 4 * sizeof(Slot));
    Row row{};
    row.c_kv[0] = 1.0f;
    row.c_kv[1] = -448.0f;
    row.k_pe[0] = 0.5f;
    row.k_pe[1] = -6.0f;
    row.k_pe[62] = -4.0f;
    row.k_pe[63] = 6.0f;
    Slot slot{};
    pack_row(row, slot);
    CHECK(slot.c_kv[0] == 0x38 && slot.c_kv[1] == 0xfe);
    CHECK(slot.k_pe[0] == 0xf1 && slot.k_pe[31] == 0x7e);
    CHECK(slot.c_scale[0] == 1.0f && slot.k_scale[3] == 1.0f);
}

void fp8() {
    Row row{}, decoded{};
    row.c_kv[0] = 448.0f;
    Slot slot{};
    for (int code = 0; code < 256; ++code) {
        const int magnitude = code & 127;
        const float x = (code & 128) ? -fp8_value(magnitude) : fp8_value(magnitude);
        row.c_kv[1] = x;
        pack_row(row, slot);
        if (magnitude == 127) {
            CHECK((slot.c_kv[1] & 127) == 126);
            slot.c_kv[1] = static_cast<std::uint8_t>(code);
            unpack(slot, decoded);
            CHECK(std::isnan(decoded.c_kv[1]));
        } else {
            CHECK(slot.c_kv[1] == code);
            unpack(slot, decoded);
            CHECK(identical(decoded.c_kv[1], x));
        }
    }
}

void fp4() {
    Row row{}, decoded{};
    row.k_pe[2] = 6.0f;
    Slot slot{};
    for (int byte = 0; byte < 256; ++byte) {
        for (int i = 0; i < 2; ++i) {
            const int code = (byte >> (4 * i)) & 15;
            const float value = fp4_values[code & 7];
            row.k_pe[i] = code & 8 ? -value : value;
        }
        pack_row(row, slot);
        CHECK(slot.k_pe[0] == byte);
        unpack(slot, decoded);
        CHECK(identical(decoded.k_pe[0], row.k_pe[0]));
        CHECK(identical(decoded.k_pe[1], row.k_pe[1]));
    }
}

void rounding() {
    Row row{};
    Slot slot{};
    row.c_kv[0] = 448.0f;
    row.k_pe[0] = 6.0f;
    for (bool latent : {true, false}) {
        const int last = latent ? 126 : 7;
        for (int i = 0; i < last; ++i) {
            const float lo = latent ? fp8_value(i) : fp4_values[i];
            const float hi = latent ? fp8_value(i + 1) : fp4_values[i + 1];
            const float mid = (lo + hi) / 2;
            const float values[] = {std::nextafter(mid, lo), mid, std::nextafter(mid, hi)};
            const int codes[] = {i, i + (i & 1), i + 1};
            for (int j = 0; j < 3; ++j) {
                for (int sign : {0, (latent ? 128 : 8)}) {
                    const float x = sign ? -values[j] : values[j];
                    row.c_kv[1] = row.k_pe[1] = x;
                    pack_row(row, slot);
                    const int code = latent ? slot.c_kv[1] : slot.k_pe[0] >> 4;
                    CHECK(code == (sign | codes[j]));
                }
            }
        }
    }
}

void scales() {
    Row row{}, decoded{};
    Slot slot{};
    for (int block = 0; block < blocks; ++block) {
        const float cs = static_cast<float>(block + 1);
        const float ks = static_cast<float>(blocks - block);
        row.c_kv[(block + 1) * latent_block - 1] = -448 * cs;
        row.k_pe[(block + 1) * rope_block - 1] = -6 * ks;
        row.c_kv[block * latent_block] = cs;
        row.k_pe[block * rope_block] = ks;
    }
    pack_row(row, slot);
    for (int block = 0; block < blocks; ++block) {
        CHECK(slot.c_scale[block] == block + 1);
        CHECK(slot.k_scale[block] == blocks - block);
        CHECK(slot.c_kv[block * latent_block] == 0x38);
        CHECK(slot.k_pe[block * rope_block / 2] == 0x02);
    }
    unpack(slot, decoded);
    CHECK(std::memcmp(&row, &decoded, sizeof(Row)) == 0);
}

void special() {
    const Row row = cases::special();
    Row decoded{};
    Slot slot{};
    pack_row(row, slot);
    unpack(slot, decoded);
    CHECK(slot.c_scale[0] == 1.0f && slot.k_scale[0] == 1.0f);
    CHECK(slot.c_kv[0] == 0x80 && slot.k_pe[0] == 0x08);
    CHECK(slot.c_scale[1] == std::numeric_limits<float>::denorm_min());
    CHECK(slot.k_scale[1] == std::numeric_limits<float>::denorm_min());
    for (bool latent : {true, false}) {
        const float* data = latent ? decoded.c_kv : decoded.k_pe;
        const int stride = latent ? latent_block : rope_block;
        CHECK(identical(data[0], -0.0f));
        for (int i = 1; i < 7; ++i) CHECK(identical(data[i], 0.0f));
        CHECK(identical(data[stride], std::numeric_limits<float>::denorm_min()));
        CHECK(identical(data[stride + 1], -data[stride]));
        CHECK(data[2 * stride] >= 0.999999f * std::numeric_limits<float>::max());
        CHECK(data[2 * stride + 1] == -data[2 * stride]);
        for (int i = 0; i < blocks * stride; ++i) CHECK(std::isfinite(data[i]));
    }
}

int nearest(float value, bool latent) {
    const int last = latent ? 126 : 7;
    const int sign = std::signbit(value) ? (latent ? 128 : 8) : 0;
    const float x = std::fabs(value);
    int best = 0;
    double distance = x;
    for (int i = 1; i <= last; ++i) {
        const double candidate = latent ? fp8_value(i) : fp4_values[i];
        const double gap = std::fabs(x - candidate);
        if (gap < distance || (gap == distance && i % 2 == 0)) {
            best = i;
            distance = gap;
        }
    }
    return sign | best;
}

void subnormals() {
    const Row row = cases::tiny();
    Slot slot{};
    Row decoded{};
    pack_row(row, slot);
    unpack(slot, decoded);
    for (bool latent : {true, false}) {
        const int stride = latent ? latent_block : rope_block;
        const float* original = latent ? row.c_kv : row.k_pe;
        const float* result = latent ? decoded.c_kv : decoded.k_pe;
        for (int b = 0; b < blocks; ++b) {
            const float scale = std::max(std::numeric_limits<float>::denorm_min(),
                                         original[b * stride] / (latent ? 448.0f : 6.0f));
            CHECK((latent ? slot.c_scale[b] : slot.k_scale[b]) == scale);
            for (int i = b * stride; i < (b + 1) * stride; ++i) {
                const int code = nearest(original[i] / scale, latent);
                const int actual = latent ? slot.c_kv[i] : (slot.k_pe[i / 2] >> (4 * (i % 2))) & 15;
                CHECK(actual == code);
                const float level = latent ? fp8_value(code & 127) : fp4_values[code & 7];
                CHECK(identical(result[i], std::copysign(level * scale, original[i])));
            }
        }
    }
}

void accuracy() {
    for (bool latent : {true, false}) {
        double squared_error = 0.0, energy = 0.0;
        const int stride = latent ? latent_block : rope_block;
        for (unsigned n = 0; n < 128; ++n) {
            const auto row = n < 64 ? cases::sample(n) : cases::wide(n);
            Slot slot{};
            Row decoded{};
            pack_row(row, slot);
            unpack(slot, decoded);
            const auto* original = latent ? row.c_kv : row.k_pe;
            const auto* result = latent ? decoded.c_kv : decoded.k_pe;
            for (int block = 0; block < blocks; ++block) {
                const int begin = block * stride;
                float peak = 0;
                for (int i = begin; i < begin + stride; ++i) {
                    if (std::isfinite(original[i])) peak = std::max(peak, std::fabs(original[i]));
                }
                CHECK(peak > 0.0f);
                const float scale = peak / (latent ? 448.0f : 6.0f);
                CHECK((latent ? slot.c_scale[block] : slot.k_scale[block]) == scale);
                for (int i = begin; i < begin + stride; ++i) {
                    const float x = std::isfinite(original[i]) ? original[i] : 0.0f;
                    const int code = latent ? slot.c_kv[i] : (slot.k_pe[i / 2] >> (4 * (i % 2))) & 15;
                    CHECK(code == nearest(x / scale, latent));
                    const double error = (static_cast<double>(result[i]) - x) / peak;
                    CHECK(std::abs(error) <= (latent ? 1.0 / 28 : 1.0 / 6) + 1e-6);
                    if (n < 64) {
                        squared_error += error * error;
                        const double normalized = static_cast<double>(x) / peak;
                        energy += normalized * normalized;
                    }
                }
            }
        }
        const double relative_l2 = std::sqrt(squared_error / energy);
        std::printf("%s relative L2 %.8f\n", latent ? "latent" : "RoPE", relative_l2);
        CHECK(relative_l2 < (latent ? 0.03 : 0.12));
    }
}

void ring() {
    std::array<Row, max_rows> rows{};
    std::array<Slot, 21> reference{}, actual{};
    for (std::uint32_t capacity = 1; capacity <= 19; ++capacity) {
        for (auto initial : {0u, capacity - 1, capacity, UINT32_MAX}) {
            std::memset(reference.data(), 0x5a, sizeof(reference));
            actual = reference;
            auto cursor = initial;
            auto expected = initial % capacity;
            // Slots on either side of the ring are canaries.
            for (unsigned step = 0; step < 24; ++step) {
                const unsigned count = 1 + step % max_rows;
                for (unsigned i = 0; i < count; ++i) {
                    rows[i] = cases::sample(step * max_rows + i);
                    pack_row(rows[i], reference[1 + expected]);
                    expected = (expected + 1) % capacity;
                }
                CHECK(pack(std::span(rows).first(count), std::span(actual).subspan(1, capacity), cursor));
                CHECK(cursor == expected);
                CHECK(std::memcmp(actual.data(), reference.data(), sizeof(actual)) == 0);
            }
        }
    }
}

void limits() {
    // Simulate near-4G-slot rings without allocating terabytes of memory.
    for (auto capacity : {1u, 3u, 8u, 31u, UINT32_MAX / 2 + 1, UINT32_MAX - 1, UINT32_MAX}) {
        for (std::uint32_t i = 1; i <= std::min(12u, capacity); ++i) {
            const auto base = capacity - i;
            for (std::uint32_t delta = 0; delta <= max_rows; ++delta) {
                const auto expected = (static_cast<std::uint64_t>(base) + delta) % capacity;
                CHECK(detail::advance(base, delta, capacity) == expected);
            }
        }
    }
}

void invalid() {
    std::array<Row, max_rows + 1> rows{};
    std::array<Slot, 2> slots{};
    std::memset(slots.data(), 0x55, sizeof(slots));
    const auto before = slots;
    std::uint32_t next = 42;
    CHECK(!pack({}, slots, next));
    CHECK(!pack(rows, slots, next));
    CHECK(!pack(std::span(rows).first(1), {}, next));
    CHECK(next == 42);
    CHECK(std::memcmp(before.data(), slots.data(), sizeof(slots)) == 0);
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const struct { std::string_view name; void (*run)(); } tests[] = {
        {"layout", layout}, {"fp8", fp8}, {"fp4", fp4}, {"rounding", rounding},
        {"scales", scales}, {"special", special}, {"subnormals", subnormals}, {"accuracy", accuracy},
        {"ring", ring}, {"limits", limits}, {"invalid", invalid}
    };
    for (const auto& test : tests) {
        if (test.name == argv[1]) {
            test.run();
            return EXIT_SUCCESS;
        }
    }
    return EXIT_FAILURE;
}
