#include <expert_io/reader.hpp>
#include "test_file.hpp"

#include <array>
#include <iostream>

int main() {
    using namespace expert_io;
    try {
        fixture::TestFile file(std::filesystem::temp_directory_path(), 1);
        Reader reader(file.path(), {Backend::io_ring, 1, 1, sector});
        if (reader.backend() != Backend::iocp || !reader.fallback_error()
            || reader.backend_name() != "IOCP (fallback)") return 1;
        reader.submit(std::array{Request{0, sector}});
        return reader.wait().front().status == Status::complete ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
