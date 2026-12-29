#include "test_support.hpp"

#include <iostream>
#include <string>

using namespace vnni_iq;

// Scan complete leaf symbols, including initialization and horizontal reduction.
// A VEX instruction cannot have a 62h (EVEX) prefix.
int main() {
    unsigned checked = 0, controls = 0;
    std::string symbol;
    bool active = false, control = false, vnni = false;
    bool vector_stack = false, dot = false;
    auto finish = [&] {
        if (!active) return;
        if (vector_stack != control || !dot) {
            std::cerr << "Unexpected code generation in " << symbol << '\n';
            std::exit(1);
        }
        ++(control ? controls : checked);
    };

    for (std::string line; std::getline(std::cin, line);) {
        if (line.ends_with(">:")) {
            finish();
            active = false;
            const auto start = line.find("::kernel<(vnni_iq::Format)");
            if (start == std::string::npos) continue;
            unsigned f, r, t;
            const auto args = line.find(')', start) + 1;
            CHECK(std::sscanf(line.c_str() + args, "%u, %uu, %uu", &f, &r, &t) == 3);
            control = r == 2 && t == 8;
            active = control || (r == 1 && t == 3) ||
                     YmmRegisterBudgetModel::accepts(static_cast<Format>(f), r, t);
            vnni = line.find(", true>") != std::string::npos;
            symbol = line;
            vector_stack = dot = false;
        } else if (active && line.find(':') != std::string::npos) {
            const auto first = line.find_first_not_of(" \t", line.find(':') + 1);
            if (first == std::string::npos) continue;
            CHECK(line.compare(first, 3, "62 ") != 0);
            CHECK(line.find("call") == std::string::npos);
            const bool stack = line.find("[rsp") != std::string::npos ||
                               line.find("[rbp") != std::string::npos;
            if (stack && line.find("mm") != std::string::npos) vector_stack = true;
            if (line.find(vnni ? "vpdpbusd" : "vpmaddubsw") != std::string::npos) dot = true;
        }
    }
    finish();
    CHECK(checked == 54 && controls == 6);
    std::cout << checked << " spill-free kernels and " << controls << " spilling controls\n";
}
