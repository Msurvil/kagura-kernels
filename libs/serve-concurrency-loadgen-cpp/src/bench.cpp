#include "loadgen/loadgen.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>

int main() {
    using namespace loadgen;
    try {
        constexpr std::size_t rounds = 32;
        MockConfig config;
        config.chunked = true;
        config.tokens = 32;
        MockServer server(config);
        Request request;
        request.url = server.url();
        Client client(request);

        std::cout << "Loopback, chunked, 32 tokens/request, 32 measured batches\n"
                  << " C     requests/s      tokens/s    client overhead (CPU us/request)\n"
                  << std::fixed << std::setprecision(2);
        for (std::size_t c : {1u, 4u, 8u, 16u}) {
            if (!verify(client, c).passed()) throw std::runtime_error("warmup parity failed");
            Batch run;
            for (std::size_t i = 0; i < rounds; ++i) {
                auto wave = client.batch(c);
                run.elapsed += wave.elapsed;
                std::move(wave.streams.begin(), wave.streams.end(), std::back_inserter(run.streams));
            }
            const auto m = summarize(run);
            if (m.completed != c * rounds || m.tokens != m.completed * config.tokens)
                throw std::runtime_error("incomplete benchmark response");
            std::cout << std::setw(2) << c << std::setw(15) << m.requests_per_second
                      << std::setw(14) << m.tokens_per_second << std::setw(20) << m.client_cpu_us << '\n';
        }
    } catch (const std::exception& ex) {
        std::cerr << "benchmark failed - " << ex.what() << '\n';
        return 1;
    }
}
