#include "perf_nsys/perf_nsys.hpp"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

using namespace perf_nsys;
namespace {
void put16(std::vector<std::uint8_t>& b, std::size_t p, std::uint16_t v) { b[p] = static_cast<std::uint8_t>(v >> 8); b[p + 1] = static_cast<std::uint8_t>(v); }
void put32(std::vector<std::uint8_t>& b, std::size_t p, std::uint32_t v) { b[p] = static_cast<std::uint8_t>(v >> 24); b[p + 1] = static_cast<std::uint8_t>(v >> 16); b[p + 2] = static_cast<std::uint8_t>(v >> 8); b[p + 3] = static_cast<std::uint8_t>(v); }
std::vector<std::uint8_t> varint(std::uint64_t v) {
  std::vector<std::uint8_t> out;
  if (v <= 0x7f) { out.push_back(static_cast<std::uint8_t>(v)); return out; }
  std::uint8_t tmp[9]; int n = 0;
  while (v && n < 9) { tmp[n++] = static_cast<std::uint8_t>(v & 0x7f); v >>= 7; }
  for (int i = n - 1; i >= 0; --i) out.push_back(static_cast<std::uint8_t>(tmp[i] | (i ? 0x80 : 0)));
  return out;
}
std::vector<std::uint8_t> record(const std::vector<std::pair<int, std::string>>& fields) {
  std::vector<std::uint8_t> header, payload;
  for (const auto& f : fields) {
    std::uint64_t serial = f.first == 1 ? 1 : f.first == 2 ? 7 : f.first == 3 ? 1 : 13 + f.second.size() * 2;
    const auto serial_bytes = varint(serial);
    header.insert(header.end(), serial_bytes.begin(), serial_bytes.end());
    if (f.first == 1) payload.push_back(static_cast<std::uint8_t>(std::stoi(f.second)));
    else if (f.first == 2) {
      double d = std::stod(f.second); std::uint64_t raw = std::bit_cast<std::uint64_t>(d);
      for (int i = 7; i >= 0; --i) payload.push_back(static_cast<std::uint8_t>(raw >> (i * 8)));
    } else if (f.first == 3) payload.push_back(static_cast<std::uint8_t>(std::stoi(f.second)));
    else payload.insert(payload.end(), f.second.begin(), f.second.end());
  }
  std::vector<std::uint8_t> out = varint(header.size() + 1);
  out.insert(out.end(), header.begin(), header.end()); out.insert(out.end(), payload.begin(), payload.end());
  return out;
}
void cell(std::vector<std::uint8_t>& page, std::size_t page_base, std::size_t index, std::uint64_t rowid, const std::vector<std::uint8_t>& payload, std::uint16_t& pointer) {
  std::vector<std::uint8_t> p = varint(payload.size()); auto r = varint(rowid); p.insert(p.end(), r.begin(), r.end()); p.insert(p.end(), payload.begin(), payload.end());
  pointer = static_cast<std::uint16_t>(page_base + 512 - p.size());
  std::copy(p.begin(), p.end(), page.begin() + pointer);
}
}
int main() {
  std::vector<std::uint8_t> db(1024, 0);
  const char magic[] = "SQLite format 3\0"; std::copy(magic, magic + 16, db.begin());
  put16(db, 16, 512); put32(db, 28, 2);
  db[100] = 0x0d; put16(db, 103, 1); put16(db, 105, 512); db[107] = 0;
  const std::string sql = "CREATE TABLE trace (round INTEGER, start_ms REAL, duration_ms REAL, name TEXT)";
  const auto master = record({{0, "table"}, {0, "trace"}, {0, "trace"}, {1, "2"}, {0, sql}});
  std::uint16_t ptr = 0; cell(db, 0, 0, 1, master, ptr); put16(db, 108, ptr);
  const std::size_t base = 512; db[base] = 0x0d; put16(db, base + 3, 2); put16(db, base + 5, 512); db[base + 7] = 0;
  const auto row1 = record({{1, "4"}, {2, "1.5"}, {3, "2"}, {0, "kernel"}});
  const auto row2 = record({{1, "4"}, {2, "1.5"}, {3, "3"}, {0, "HtoD"}});
  std::vector<std::uint8_t> c1 = varint(row1.size()); c1.push_back(1); c1.insert(c1.end(), row1.begin(), row1.end());
  std::vector<std::uint8_t> c2 = varint(row2.size()); c2.push_back(2); c2.insert(c2.end(), row2.begin(), row2.end());
  const std::uint16_t p1 = static_cast<std::uint16_t>(512 - c1.size());
  const std::uint16_t p2 = static_cast<std::uint16_t>(p1 - c2.size());
  std::copy(c1.begin(), c1.end(), db.begin() + base + p1); std::copy(c2.begin(), c2.end(), db.begin() + base + p2);
  put16(db, base + 8, p1); put16(db, base + 10, p2);
  const std::string path = "sqlite_trace_fixture.db"; { std::ofstream f(path, std::ios::binary); f.write(reinterpret_cast<const char*>(db.data()), db.size()); }
  std::vector<EventRecord> rows; std::string error;
  assert(SqliteTraceReader::read_records(path, rows, "trace", &error));
  assert(rows.size() == 2 && rows[0].name == "kernel" && rows[1].name == "HtoD");
  std::remove(path.c_str());
  return 0;
}
