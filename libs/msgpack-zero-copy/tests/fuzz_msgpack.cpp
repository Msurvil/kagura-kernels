// SPDX-License-Identifier: MIT
#include <msgpack/msgpack.hpp>
#include "check.hpp"

#include <algorithm>
#include <array>
#include <random>

namespace {

using namespace msgpack;
using Buffer = std::vector<std::byte>;

ErrorCode transcode_token(MsgPackReader& r, MsgPackWriter& w, std::uint64_t& pending) {
    Type type{};
    auto error = r.peek_type(type);
    if (error != ErrorCode::Ok) return error;
    bool flag = false;
    std::uint64_t u = 0;
    std::int64_t i = 0;
    float f = 0;
    double d = 0;
    std::string_view str;
    Bytes bin;
    Extension ext{};
    std::uint32_t count = 0;
    switch (type) {
    case Type::Nil:
        error = r.read_nil();
        if (error == ErrorCode::Ok) OK(w.write_nil());
        break;
    case Type::Bool:
        error = r.read_bool(flag);
        if (error == ErrorCode::Ok) OK(w.write_bool(flag));
        break;
    case Type::UInt:
        error = r.read_uint(u);
        if (error == ErrorCode::Ok) OK(w.write_uint(u));
        break;
    case Type::Int:
        error = r.read_int(i);
        if (error == ErrorCode::Ok) OK(w.write_int(i));
        break;
    case Type::Float32:
        error = r.read_float(f);
        if (error == ErrorCode::Ok) OK(w.write_float(f));
        break;
    case Type::Float64:
        error = r.read_double(d);
        if (error == ErrorCode::Ok) OK(w.write_double(d));
        break;
    case Type::String:
        error = r.read_string(str);
        if (error == ErrorCode::Ok) OK(w.write_string(str));
        break;
    case Type::Binary:
        error = r.read_bin(bin);
        if (error == ErrorCode::Ok) OK(w.write_bin(bin));
        break;
    case Type::Ext:
        error = r.read_ext(ext);
        if (error == ErrorCode::Ok) OK(w.write_ext(ext.type, ext.data));
        break;
    case Type::Array:
        error = r.read_array_header(count);
        if (error == ErrorCode::Ok) {
            pending += count;
            OK(w.write_array_header(count));
        }
        break;
    case Type::Map:
        error = r.read_map_header(count);
        if (error == ErrorCode::Ok) {
            pending += std::uint64_t{2} * count;
            OK(w.write_map_header(count));
        }
        break;
    case Type::Invalid:
        CHECK(false);
    }
    return error;
}

ErrorCode transcode(MsgPackReader& reader, Buffer& output) {
    output.clear();
    MsgPackWriter writer(output);
    // Determine the subtree boundary independently of the reader's stack.
    std::uint64_t pending = 1;
    do {
        --pending;
        const auto start = reader.position();
        const auto depth = reader.depth();
        const auto error = transcode_token(reader, writer, pending);
        if (error != ErrorCode::Ok) {
            CHECK(reader.position() == start && reader.depth() == depth);
            return error;
        }
        CHECK(reader.position() > start);
        CHECK((pending == 0) == (reader.depth() == 0));
    } while (pending != 0);
    return ErrorCode::Ok;
}

bool probe(Bytes input, std::size_t limit) {
    MsgPackReader skip(input, limit);
    MsgPackReader typed(input, limit);
    Buffer canonical, second;
    do {
        const auto pos = skip.position();
        const auto result = skip.skip_value();
        CHECK(result == transcode(typed, canonical));
        if (result != ErrorCode::Ok) {
            CHECK(skip.position() == pos && skip.depth() == 0);
            return false;
        }
        CHECK(skip.position() == typed.position() && skip.position() > pos);
        CHECK(canonical.size() <= skip.position() - pos);
        MsgPackReader again(canonical, limit);
        OK(transcode(again, second));
        CHECK(again.at_end() && canonical == second);
    } while (!skip.at_end());
    return true;
}

Buffer rpc_seed() {
    Buffer bytes;
    MsgPackWriter w(bytes);
    OK(w.write_map_header(3));
    OK(w.write_string("id"));
    OK(w.write_uint(10000000000ULL));
    OK(w.write_string("options"));
    OK(w.write_array_header(4));
    OK(w.write_float(0.75f));
    OK(w.write_bool(false));
    OK(w.write_nil());
    OK(w.write_int(-100000));
    OK(w.write_string("tokens"));
    OK(w.write_array_header(2));
    const std::array<std::byte, 16> data{};
    OK(w.write_bin(data));
    OK(w.write_ext(-1, Bytes(data).first(8)));
    return bytes;
}

} // namespace

int main() {
    std::mt19937 rng(0x514d504b);
    const auto pick = [&](std::size_t n) { return static_cast<std::size_t>(rng()) % n; };
    const auto byte = [&] { return static_cast<std::byte>(pick(256)); };
    const auto rpc = rpc_seed();
    Buffer deep(63, std::byte{0x91});
    deep.push_back(std::byte{0x80});
    CHECK(probe(rpc, 64));
    CHECK(probe(deep, 64));

    // Exercise every tag with enough zero padding for its immediate fields.
    for (unsigned tag = 0; tag < 256; ++tag) {
        Buffer sample(40);
        sample.front() = static_cast<std::byte>(tag);
        CHECK(probe(sample, 64) == (tag != 0xc1));
    }

    unsigned accepted = 0;
    constexpr unsigned trials = 20000;
    for (unsigned iteration = 0; iteration < trials; ++iteration) {
        Buffer input;
        switch (pick(4)) {
        case 0: input = deep; break;
        case 1:
            input.resize(1 + pick(128));
            std::generate(input.begin(), input.end(), byte);
            break;
        default: input = rpc; break;
        }
        const auto edits = 1 + pick(6);
        for (std::size_t j = 0; j < edits && !input.empty(); ++j) {
            const auto pos = pick(input.size());
            const auto it = input.begin() + static_cast<std::ptrdiff_t>(pos);
            switch (pick(6)) {
            case 0: input[pos] ^= static_cast<std::byte>(1u << pick(8)); break;
            case 1: input[pos] = byte(); break;
            case 2: input.resize(pos); break;
            case 3: input.erase(it); break;
            case 4: {
                // Sequence the PRNG draws identically on every compiler.
                const auto copies = 1 + pick(8);
                input.insert(it, copies, byte());
                break;
            }
            default: input[pos] = static_cast<std::byte>(0xc0 + pick(32)); break;
            }
        }
        if (probe(input, pick(65))) ++accepted;
    }
    CHECK(accepted != 0 && accepted != trials);
    std::cout << trials << " mutations, " << accepted << " valid streams, "
              << trials - accepted << " rejected\n";
}
