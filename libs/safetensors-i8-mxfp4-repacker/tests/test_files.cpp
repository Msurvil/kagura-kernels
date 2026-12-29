#include <mxfp4/repacker.hpp>

#include "synthetic.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>

using namespace mxfp4;

int main(int argc, char** argv) try {
    const auto bytes = synthetic::matrix(57, 2304, false);
    const std::filesystem::path src = argc == 2 ? argv[1] : "test-files.safetensors";
    const std::filesystem::path dst = "test-files.mxfp4";
    {
        FileWriter fixture(src);
        fixture.write(bytes);
        fixture.close();
        try {
            fixture.write(bytes);
            return 1;
        } catch (const std::runtime_error&) {}
        try {
            FileWriter duplicate(src);
            return 1;
        } catch (const std::runtime_error&) {}
    }
    if (argc == 2) return 0;

    {
        FileReader input(src);
        Mxfp4Repacker plan(input, {true, true});
        FileWriter file(dst);
        plan.repack(file);
        file.close();
        FileReader result(dst);
        plan.verify(result);
        synthetic::Buffer actual(static_cast<std::size_t>(result.size()));
        result.read(0, actual);

        MemoryReader memory(bytes);
        Mxfp4Repacker independent(memory, {true, true, Backend::scalar});
        synthetic::Buffer expected(actual.size());
        MemoryWriter output(expected);
        independent.repack(output);
        if (actual != expected) throw std::runtime_error("file and memory output differ");
        try {
            result.read(result.size(), actual);
            return 1;
        } catch (const std::out_of_range&) {}
    }
    std::filesystem::remove(src);
    std::filesystem::remove(dst);
    try {
        FileReader missing(src);
        return 1;
    } catch (const std::runtime_error&) {}
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
