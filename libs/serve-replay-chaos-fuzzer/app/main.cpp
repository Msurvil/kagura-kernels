#include "chaos/replay.hpp"

#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

template<class T>
T decimal(std::string_view input) {
    T value{};
    const auto parsed = std::from_chars(input.data(), input.data() + input.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size()) {
        throw std::invalid_argument("expected an unsigned decimal integer");
    }
    return value;
}

chaos::Script load(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "replay") {
        std::ifstream file(argv[2], std::ios::binary | std::ios::ate);
        const std::streamoff size = file.tellg();
        if (size < 0 || size > 128 * 1024 * 1024) {
            throw std::runtime_error("cannot open script or file exceeds 128 MiB");
        }
        std::string json(static_cast<std::size_t>(size), '\0');
        file.seekg(0);
        if (!file.read(json.data(), static_cast<std::streamsize>(size))) {
            throw std::runtime_error("cannot read script");
        }
        return chaos::decode_script(json);
    }
    if (argc >= 4 && argc <= 6 && std::string_view(argv[1]) == "run") {
        const auto seed = decimal<std::uint64_t>(argv[2]);
        const auto count = decimal<std::size_t>(argv[3]);
        chaos::Injection injection;
        if (argc >= 5) {
            injection.fault = chaos::parse_fault(argv[4]);
        }
        if (argc == 6) {
            injection.target = decimal<std::uint32_t>(argv[5]);
        }
        return chaos::ChaosScenarioGenerator(seed).generate(count, injection);
    }
    throw std::invalid_argument("usage: serve-replay-chaos-fuzzer run SEED COUNT [FAULT [ID]] | replay FILE");
}

void summarize(const chaos::Report& report) {
    std::cerr << "requests=" << report.requests << " finished=" << report.finished
              << " peak_slots=" << report.peak_slots << " active_slots=" << report.active_slots
              << " leaked_pages=" << report.leaked_pages << " open_fds=" << report.open_fds
              << " wrong_status=" << report.wrong_status << " corrupt_frames=" << report.corrupt_frames
              << " schedule_errors=" << report.schedule_errors
              << " injected_client=" << report.injected_client << " hash=" << report.trace_hash << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto script = load(argc, argv);
        const auto report = chaos::MockStreamingServer(script.events.size()).replay(script);
        summarize(report);
        int code = 0;
        if (!report.ok()) {
            const auto reduced = chaos::shrink_seed_event_subset(script);
            std::cerr << "minimized with " << reduced.probes << " probes\n";
            summarize(reduced.after);
            std::cout << chaos::encode_script(reduced.script) << '\n';
            code = 1;
        } else {
            if (script.injection.fault != chaos::Fault::none) {
                throw std::runtime_error(report.injected_client == 0 ?
                    "no eligible client for injection" : "oracle missed injected fault");
            }
            std::cout << chaos::encode_script(script) << '\n';
        }
        std::cout.flush();
        if (!std::cout) {
            throw std::runtime_error("could not write script");
        }
        return code;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
