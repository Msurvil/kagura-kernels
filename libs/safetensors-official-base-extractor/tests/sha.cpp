#include <base_extractor/sha256.hpp>

#include <iostream>
#include <stdexcept>
#include <string>

using namespace base_extractor;

void check(const std::string& input, const std::string& expected) {
    if (sha256(input) != expected) throw std::runtime_error("one-shot SHA-256 mismatch");
    for (std::size_t stride : {1u, 7u, 63u, 64u, 65u, 1024u}) {
        Sha256 hash;
        for (std::size_t i = 0; i < input.size(); i += stride) {
            hash.update(std::string_view(input).substr(i, stride));
        }
        hash.update({});
        if (hash.hex() != expected || hash.hex() != expected) {
            throw std::runtime_error("incremental SHA-256 mismatch");
        }
    }
}

int main() {
    try {
        check("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        check("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        check("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        check(std::string(1'000'000, 'a'),
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
        std::string binary;
        for (int i = 0; i < 120; ++i) binary += static_cast<char>(i);
        check(binary.substr(0, 55), "463eb28e72f82e0a96c0a4cc53690c571281131f672aa229e0d45ae59b598b59");
        check(binary.substr(0, 64), "fdeab9acf3710362bd2658cdc9a29e8f9c757fcf9811603a8c447cd1d9151108");
        check(binary, "f52b23db1fbb6ded89ef42a23ce0c8922c45f25c50b568a93bf1c075420bbb7c");
        Sha256 stream;
        stream.update("a");
        if (stream.hex() != sha256("a")) return 1;
        stream.update("bc");
        if (stream.hex() != sha256("abc")) return 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
