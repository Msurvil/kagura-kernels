#include "traffic.hpp"

int main() {
    const auto name = support::unique_name();
    shmipc::Endpoint parent(name, shmipc::Role::Parent);
    shmipc::Endpoint child(name, shmipc::Role::Child);

    std::thread requests([&] { test::transmit(parent, 1); });
    std::thread consume_requests([&] { test::verify(child, 1); });
    std::thread responses([&] { test::transmit(child, 2); });
    std::thread consume_responses([&] { test::verify(parent, 2); });
    requests.join();
    consume_requests.join();
    responses.join();
    consume_responses.join();

    shmipc::MessageInfo info;
    CHECK(parent.try_receive({}, info) == shmipc::Status::Empty);
    CHECK(child.try_receive({}, info) == shmipc::Status::Empty);
}
