#include "race_workload.hpp"
#include "support.hpp"

int main() {
    CHECK(race_workload::run() == 0);
}
