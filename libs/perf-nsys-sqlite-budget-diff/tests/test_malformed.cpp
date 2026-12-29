#include "perf_nsys/perf_nsys.hpp"
#include <cassert>
#include <sstream>
#include <vector>
using namespace perf_nsys;
int main() {
  std::istringstream bad("round,start,duration,name\n1,0,not-a-number,kernel\n");
  std::string error;
  std::vector<EventRecord> rows;
  assert(!TraceLoader::read_records(bad, rows, 0, &error));
  std::istringstream short_csv("round,start,duration,name\n1,0,2\n");
  rows.clear();
  assert(!TraceLoader::read_records(short_csv, rows, 0, &error));
  return 0;
}
