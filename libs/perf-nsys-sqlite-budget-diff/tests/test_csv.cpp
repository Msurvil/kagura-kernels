#include "perf_nsys/perf_nsys.hpp"
#include <cassert>
#include <sstream>
#include <vector>
using namespace perf_nsys;
int main() {
  std::istringstream input("round,start_ms,duration_ms,name\n1,0,2.5,\"kernel,main\"\n1,2.5,1,HtoD\n");
  std::vector<EventRecord> rows;
  std::string error;
  assert(TraceLoader::read_records(input, rows, 0, &error));
  assert(rows.size() == 2 && rows[0].name == "kernel,main" && rows[1].round == 1);
  std::istringstream tsv("round\tstart\tdur\tevent\n2\t0\t3\tgraph launch\n");
  rows.clear();
  assert(TraceLoader::read_records(tsv, rows, 0, &error));
  assert(rows.size() == 1 && rows[0].duration_ms == 3.0);
  return 0;
}
