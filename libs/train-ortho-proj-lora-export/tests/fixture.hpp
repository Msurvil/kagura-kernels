#pragma once

#include "support.hpp"

namespace test {

// A byte-level fixture for example(), independent of the reader and writer.
inline std::vector<std::byte> fixture() {
    static constexpr char bytes[] =
        "GGUF\3\0\0\0" "\2\0\0\0\0\0\0\0" "\5\0\0\0\0\0\0\0"
        "\x14\0\0\0\0\0\0\0" "general.architecture" "\x08\0\0\0"
        "\5\0\0\0\0\0\0\0" "llama"
        "\x0c\0\0\0\0\0\0\0" "general.type" "\x08\0\0\0"
        "\7\0\0\0\0\0\0\0" "adapter"
        "\x0c\0\0\0\0\0\0\0" "adapter.type" "\x08\0\0\0"
        "\4\0\0\0\0\0\0\0" "lora"
        "\x12\0\0\0\0\0\0\0" "adapter.lora.alpha" "\6\0\0\0" "\0\0\xc0\x3f"
        "\x11\0\0\0\0\0\0\0" "general.alignment" "\4\0\0\0" "\x20\0\0\0"
        "\x1a\0\0\0\0\0\0\0" "blk.0.attn_q.weight.lora_a" "\2\0\0\0"
        "\3\0\0\0\0\0\0\0" "\2\0\0\0\0\0\0\0" "\0\0\0\0" "\0\0\0\0\0\0\0\0"
        "\x1a\0\0\0\0\0\0\0" "blk.0.attn_q.weight.lora_b" "\2\0\0\0"
        "\2\0\0\0\0\0\0\0" "\2\0\0\0\0\0\0\0" "\0\0\0\0" "\x20\0\0\0\0\0\0\0"
        "\0\0\0\0\0\0\0\0\0"
        "\0\0\x80\x3f" "\0\0\0\x80" "\0\0\0\x3f" "\0\0\0\xc0" "\0\0\x80\x40" "\0\0\0\xc1"
        "\0\0\0\0\0\0\0\0"
        "\0\0\xa0\x3f" "\0\0\x80\xbe" "\0\0\x80\xbf" "\0\0\0\x40"
        "\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
    static_assert(sizeof(bytes) - 1 == 416);
    const auto raw = std::as_bytes(std::span(bytes, sizeof(bytes) - 1));
    return {raw.begin(), raw.end()};
}

} // namespace test
