#include "support.hpp"

int main() {
    test::check(test::hash("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    test::check(test::hash("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string data = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    test::check(test::hash(data) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    std::string block(1000, 'a');
    stgguf::Sha256 s;
    for (int i = 0; i < 1000; ++i) s.update(test::view(block));
    test::check(test::hex(s.digest()) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    auto input = test::view(block);
    const auto wanted = test::hash(block);
    for (std::size_t split = 0; split <= input.size(); ++split) {
        stgguf::Sha256 chunked;
        chunked.update(input.first(split));
        chunked.update({});
        test::check(test::hex(chunked.digest()) == test::hash(std::string_view(block).substr(0, split)));
        chunked.update(input.subspan(split));
        test::check(test::hex(chunked.digest()) == wanted);
    }
}
