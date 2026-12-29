// SPDX-License-Identifier: MIT
#include "check.hpp"

#include <smocc/ptxas.hpp>
#include <smocc/table.hpp>

#include <algorithm>
#include <array>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

namespace {
using namespace smocc;
using View = std::string_view;

void parser() {
    constexpr View log =
        "ptxas warning : Registers are spilled to local memory in function 'k', 2 bytes spill stores\r\n"
        "ptxas info    : 0 bytes gmem\r\n"
        "ptxas info    : Function properties for helper\r\n"
        "    32 bytes stack frame, 2 bytes spill stores, 1 bytes spill loads\r\n"
        "ptxas info    : Compiling entry function 'k' for 'sm_86'\r\n"
        "ptxas info    : Function properties for k\r\n"
        "    688 bytes stack frame, 556 bytes spill stores, 556 bytes spill loads\r\n"
        "ptxas info    : Used 32 registers, used 0 barriers, 688 bytes cumulative stack size, "
        "1024 bytes smem, 360 bytes cmem[0], 8 bytes cmem[2]\r\n"
        "ptxas info    : Compile time = 1.2 ms\r\n"
        "ptxas info : Compiling entry function '_Z5axpyv' for 'sm_120a'\n"
        "ptxas info : Function properties for _Z5axpyv\n"
        "  0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info : Used 8 registers, used 2 barriers\n"
        "ptxas info : Compiling entry function 'tile' for 'sm_89'\n"
        "ptxas info : Used 24 registers, 8+16 bytes smem, 1 byte lmem";
    PtxasParser p(log);
    Entry e;
    CHECK(p.next(e) == ParseCode::entry);
    CHECK(e.arch == Arch::sm_86 && e.function == "k" && p.line() == 9);
    CHECK(e.kernel.stack_bytes == 688 && e.kernel.spill_store_bytes == 556);
    CHECK(e.kernel.spill_load_bytes == 556 && e.kernel.lmem_bytes == 0);
    CHECK(e.kernel.registers_per_thread == 32 && e.kernel.smem_bytes == 1024);
    CHECK(solve(e.kernel).spill_violation);
    CHECK(p.next(e) == ParseCode::entry);
    CHECK(e.function == "_Z5axpyv" && e.arch == Arch::sm_120);
    CHECK(e.kernel.barriers == 2 && e.kernel.registers_per_thread == 8);
    CHECK(e.kernel.smem_bytes == 0 && !solve(e.kernel).spill_violation);
    CHECK(p.next(e) == ParseCode::entry);
    CHECK(e.function == "tile" && e.arch == Arch::sm_89);
    CHECK(e.kernel.lmem_bytes == 1 && e.kernel.smem_bytes == 24);
    CHECK(solve(e.kernel).spill_violation);
    CHECK(p.next(e) == ParseCode::end);
    CHECK(p.next(e) == ParseCode::end);

    PtxasParser legacy("Function properties for vec\n 0 bytes stack frame, 1 byte spill load\n"
                       "Used 9 registers, 2 bytes cumulative stack size\n"
                       "Used 6 registers, 64 bytes cmem[0]\n");
    CHECK(legacy.next(e) == ParseCode::entry);
    CHECK(!e.arch && e.function == "vec");
    CHECK(e.kernel.spill_load_bytes == 1 && e.kernel.stack_bytes == 2);
    CHECK(legacy.next(e) == ParseCode::entry);
    CHECK(e.function.empty() && e.kernel.registers_per_thread == 6);
    CHECK(legacy.next(e) == ParseCode::end);

    PtxasParser tabs("ptxas\tinfo : Compiling entry function 'test' for 'sm_120f'\n"
                     "ptxas\tinfo : Function properties for 'test'\n"
                     "ptxas info : Used\t32\tregisters, 4\tbytes\tlmem\n");
    CHECK(tabs.next(e) == ParseCode::entry);
    CHECK(e.function == "test" && e.arch == Arch::sm_120 && e.kernel.lmem_bytes == 4);
    CHECK(tabs.next(e) == ParseCode::end);
}

void parser_errors() {
    Entry e;
    CHECK(PtxasParser("").next(e) == ParseCode::empty);
    CHECK(PtxasParser("ptxas info : 0 bytes gmem\n").next(e) == ParseCode::empty);
    CHECK(PtxasParser("ptxas fatal : error").next(e) == ParseCode::assembly_error);
    CHECK(PtxasParser("ptxas foo, line 7; error : broken").next(e) == ParseCode::assembly_error);
    CHECK(PtxasParser("Compiling entry function 'x' for 'sm_90'\nUsed 1 register").next(e)
          == ParseCode::unsupported_arch);
    CHECK(PtxasParser("Compiling entry function 'x' for 'sm_86'").next(e)
          == ParseCode::missing_registers);
    CHECK(PtxasParser("Compiling entry function 'x' for 'sm_86'\n"
                      "Compiling entry function 'y' for 'sm_89'").next(e)
          == ParseCode::missing_registers);
    for (View bad : {"Compiling entry function 'no end", "Used -1 registers",
                     "Used 4294967296 registers", "Used 4 registers, 1 bytes lmem, 0 bytes lmem",
                     "Used 4 registers, 18446744073709551616 bytes lmem",
                     "Used 1 register, 18446744073709551615+1 bytes smem",
                     "Used 6 registers, ??? bytes lmem", "-4 bytes spill stores",
                     "Used 2 registers, 12 bytes spill loads extra", "Used 4 registers,",
                     "Used 4 registers, 0 bytes cmem[0] 1 bytes lmem", "Used 9registers"}) {
        CHECK(PtxasParser(bad).next(e) == ParseCode::malformed);
    }
    PtxasParser late("Used 32 registers\nCompiling entry function 'unfinished' for 'sm_86'\n");
    CHECK(late.next(e) == ParseCode::entry);
    CHECK(late.next(e) == ParseCode::missing_registers && late.line() == 2);
}

struct Comma final : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};

void tables() {
    std::array<Row, 2> rows{{
        {"a,\"b\n\\\t", {41, 96, 0, 0, 2, 2, 5}},
        {"other", {32, 64, 128, 1}, preset(Arch::sm_120)}
    }};
    std::ostringstream json;
    json.imbue(std::locale(std::locale::classic(), new Comma));
    json << std::hex << std::fixed << std::setprecision(1);
    const auto summary = write_table(json, rows, Format::json);
    CHECK(summary.spill_violation && !summary.invalid);
    const std::string data = json.str();
    CHECK(data.starts_with("[{\"function\":\"a,\\\"b\\u000a\\\\\\u0009\",\"arch\":\"sm_86\""));
    CHECK(data.find("\"occupancy_pct\":81.25,") != std::string::npos);
    CHECK(data.find("\"flops_per_byte\":1.25,") != std::string::npos);
    CHECK(data.find("\"flops_per_byte\":null,") != std::string::npos);
    CHECK(data.find("\"spill_violation\":true,") != std::string::npos);
    CHECK(data.ends_with("}]\n"));

    std::ostringstream csv;
    write_table(csv, rows, Format::csv);
    CHECK(csv.str().starts_with("function,arch,status,registers_per_thread,"));
    CHECK(csv.str().find("\n\"a,\"\"b\n\\\t\",sm_86,ok,41,96,") != std::string::npos);
    CHECK(csv.str().find(",,idle,0,0,0\n") != std::string::npos);
    std::ostringstream empty;
    write_table(empty, {}, Format::json);
    CHECK(empty.str() == "[]\n");
    rows[0].kernel.block_threads = 0;
    std::ostringstream invalid;
    CHECK(write_table(invalid, rows, Format::csv).invalid);
    CHECK(invalid.str().find(",invalid_threads,") != std::string::npos);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::string_view test = argv[1];
    if (test == "parser") parser();
    else if (test == "parser_errors") parser_errors();
    else if (test == "tables") tables();
    else return 1;
}
