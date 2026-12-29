#include "support.hpp"

int main() {
    fx::write("cli-a.gguf", fx::gguf({
        {"layer.0", 0, {2, 3}, fx::repeated(1, 6)}
    }));
    fx::write("cli-b.safetensors", fx::safe({
        {"layer.0", "BF16", {2, 3}, fx::repeated(2, 6, true)}
    }));
}
