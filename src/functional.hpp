// Phase 1 simulator: runs each instruction to completion in program order,
// with no notion of time. It is the golden model the cycle-level simulator
// and, later, the Verilog design are checked against.
#pragma once

#include <cstdint>
#include <vector>

#include "isa.hpp"
#include "memory.hpp"

namespace accel {

struct FunctionalStats {
  uint64_t instructions = 0;
  uint64_t macs = 0;
  uint64_t bytes_copied = 0;
};

class FunctionalSim {
 public:
  explicit FunctionalSim(Memory& memory) : memory_(memory) {}

  // Runs until HALT. Throws SimError on a bad instruction or if the program
  // runs off its end or past max_instructions.
  FunctionalStats run(const std::vector<Instr>& program,
                      uint64_t max_instructions = 1ULL << 32);

 private:
  Memory& memory_;
};

}  // namespace accel
