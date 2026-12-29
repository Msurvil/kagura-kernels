#pragma once

#include "tdml/json.hpp"

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace test {

inline void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) {
        std::cerr << at.file_name() << '(' << at.line() << ") check failed\n";
        std::exit(EXIT_FAILURE);
    }
}

template<class Error = std::invalid_argument, class F>
void rejects(F&& f, std::source_location at = std::source_location::current()) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    check(false, at);
}

inline tdml::Shard shard(std::size_t index) {
    const auto id = std::to_string(index);
    return {"id-" + id, "train/" + id + ".bin", 1000 + index, index, tdml::sha256(id),
            "gold", "set-A", "2024-02-29T12:34:56Z"};
}

inline std::vector<tdml::Shard> records(std::size_t count) {
    std::vector<tdml::Shard> result;
    result.reserve(count);
    for (std::size_t i = 0; i < count; ++i) result.push_back(shard(i));
    return result;
}

} // namespace test
