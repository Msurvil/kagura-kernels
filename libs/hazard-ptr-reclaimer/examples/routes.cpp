// SPDX-License-Identifier: MIT
#include <hazard_ptr_reclaimer/read_mostly_cell.hpp>

#include <array>
#include <iostream>
#include <memory>
#include <thread>

struct Routes {
    unsigned revision;
    std::array<unsigned, 2> weights;
};

template<class Domain>
bool demonstrate() {
    Domain domain(2);
    hpr::ReadMostlyCell<Routes, Domain> routes(
        domain, std::make_unique<Routes>(Routes{1, {80, 20}}));
    auto reader = domain.register_thread();
    {
        const auto original = routes.read(reader);
        std::thread update([&] {
            auto writer = domain.register_thread();
            auto next = std::make_unique<Routes>(Routes{2, {30, 70}});
            // One update always fits in a fresh registration.
            if (!routes.try_store(writer, next)) std::terminate();
            writer.scan();
        });
        update.join();
        std::cout << "held revision " << original->revision
                  << ", first weight " << original->weights[0] << '\n';
        if (original->revision != 1 || original->weights[0] != 80) return false;
    }
    auto current = routes.read(reader);
    std::cout << "new revision " << current->revision
              << ", first weight " << current->weights[0] << '\n';
    return current->revision == 2 && current->weights[0] == 30;
}

int main() {
    return demonstrate<hpr::HazardDomain>() && demonstrate<hpr::EpochDomain>() ? 0 : 1;
}
