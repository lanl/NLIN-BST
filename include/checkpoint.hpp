#pragma once
#include "config.hpp"
#include "decomp.hpp"
#include "field.hpp"
#include <cstdint>
#include <string>

struct CheckpointInfo {
    std::int64_t step = 0;
    std::int64_t diag_count = 0;
    double time = 0.0;
    double last_diag_time = 0.0;
    double initial_control_energy = 0.0;
    double cumulative[6] = {0, 0, 0, 0, 0, 0};
    bool has_energy_ledger = false;
};

void write_checkpoint(const std::string& path, const Params& p,
                      const Decomp& d, const State& state,
                      const CheckpointInfo& info);
CheckpointInfo read_checkpoint(const std::string& path, const Params& p,
                               const Decomp& d, State& state);
