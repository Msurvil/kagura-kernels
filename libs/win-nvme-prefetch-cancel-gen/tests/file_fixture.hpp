#pragma once

#include "check.hpp"

#include <chrono>
#include "../support/fixture.hpp"
#include <thread>

namespace test {

using support::File;

template<class Predicate>
void eventually(Predicate done) {
    using namespace std::chrono;
    const auto deadline = steady_clock::now() + seconds(15);
    while (!done()) {
        CHECK(steady_clock::now() < deadline);
        std::this_thread::yield();
    }
}

} // namespace test
