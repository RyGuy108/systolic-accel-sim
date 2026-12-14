#include "functional.hpp"

#include <exception>

#include "ops.hpp"

namespace accel {

FunctionalStats FunctionalSim::run(const std::vector<Instr>& program,
                                   uint64_t max_instructions) {
  FunctionalStats stats;
  for (size_t pc = 0;; ++pc) {
    if (pc >= program.size()) throw SimError(pc, "ran past the end without halt");
    if (stats.instructions >= max_instructions) {
      throw SimError(pc, "instruction limit reached");
    }
    const Instr& instr = program[pc];
    ++stats.instructions;
    try {
      validate(instr, memory_);
      switch (instr.op) {
        case Opcode::kHalt:
          return stats;
        case Opcode::kSync:
          break;  // every copy already finished
        case Opcode::kLoad:
        case Opcode::kStore:
        case Opcode::kDma:
          execute_copy(instr, memory_);
          stats.bytes_copied += static_cast<uint64_t>(instr.rows) * instr.cols;
          break;
        case Opcode::kMatmul:
          execute_matmul(instr, memory_);
          stats.macs += useful_macs(instr);
          break;
        case Opcode::kAdd:
        case Opcode::kRelu:
        case Opcode::kRequant:
          execute_vector(instr, memory_);
          break;
      }
    } catch (const SimError&) {
      throw;
    } catch (const std::exception& error) {
      throw SimError(pc, std::string(opcode_name(instr.op)) + ": " + error.what());
    }
  }
}

}  // namespace accel
