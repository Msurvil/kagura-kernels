#include "check.hpp"
#include "nvme/reader.hpp"

#include <chrono>
#include <fstream>
#include <string>
#include <vector>

using namespace nvme;

int main() {
    constexpr auto s = sector_bytes;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::path("splitter-test-" + std::to_string(stamp) + ".bin");
    CHECK(!std::filesystem::exists(path) && !FileReader(path).is_open());
    std::vector<std::byte> bytes(2 * 1024 * kib + 23);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::byte>((i * 17 + i / 251) % 256);
    }
    {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        file.close();
        CHECK(file.good());
    }
    {
        FileReader file(path);
        MemoryReader memory(bytes);
        CHECK(file.is_open() && file.size() == memory.size());
        constexpr ReadSpan reads[]{{1240 * kib + 7, 240 * kib}, {0, 0}, {41, 600 * kib},
                                   {600 * kib - 9, s + 20}, {606 * kib, 55}};
        ReadPlan plan;
        CHECK(ReadPlanBuilder(2 * s).build(reads, file.size(), {8, 256 * kib}, plan) == PlanError::none);
        alignas(sector_bytes) static std::array<std::byte, 256 * kib + 1> scratch{};
        std::array<std::vector<std::byte>, 5> disk, mock;
        std::array<Buffer, 5> outputs{};
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            disk[i].resize(static_cast<std::size_t>(reads[i].length));
            outputs[i] = disk[i];
        }
        CHECK(!execute(plan, file, Buffer(scratch).subspan(1), outputs));
        CHECK(!execute(plan, memory, Buffer(scratch).first(s), outputs));
        CHECK(!execute(plan, MemoryReader(std::span(bytes).first(1024 * kib)), scratch, outputs));
        CHECK(execute(plan, file, scratch, outputs));
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            mock[i].resize(disk[i].size());
            outputs[i] = mock[i];
        }
        CHECK(execute(plan, memory, scratch, outputs));
        CHECK(mock == disk);
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            CHECK(std::equal(mock[i].begin(), mock[i].end(), bytes.data() + reads[i].offset));
        }
        const auto shifted = Buffer(scratch).subspan(1, s);
        CHECK(!memory.read({0, s}, shifted) && !file.read({0, s}, shifted));
        const auto block = Buffer(scratch).first(s);
        CHECK(file.read({3 * s, s}, block));
        CHECK(std::equal(block.begin(), block.end(), bytes.data() + 3 * s));
        for (const auto cmd : {ReadCommand{0, 0}, ReadCommand{1, s}, ReadCommand{0, 2 * s},
                               ReadCommand{2 * 1024 * kib, s}}) {
            CHECK(!file.read(cmd, block) && !memory.read(cmd, block));
        }
    }
    CHECK(std::filesystem::remove(path));
}
