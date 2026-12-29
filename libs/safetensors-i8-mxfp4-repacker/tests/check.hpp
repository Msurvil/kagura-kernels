#pragma once

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string(__FILE__) + ":" + std::to_string(__LINE__) + " failed: " #expr); } while (false)

template<class Function>
void rejects(Function attempt) {
    try {
        attempt();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("expected rejection");
}

void test();

int main() try {
    test();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
