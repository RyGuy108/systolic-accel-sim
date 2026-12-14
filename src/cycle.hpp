// Phase 2 simulator: cycle-level timing for the core, the DMA engine, the
// scratchpad banks, the 8x8 weight-stationary systolic array and the vector
// unit. Results are bit-identical to FunctionalSim; what this adds is time.
#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

#include "isa.hpp"
#include "memory.hpp"

namespace accel {

struct TimingConfig {
  uint32_t spm_banks = 8;           // word-interleaved banks
  uint32_t bank_word_bytes = 8;     // each bank port moves one 8-byte word per cycle
  uint32_t dram_latency = 100;      // cycles before a DRAM-side DMA moves its first byte
  uint32_t spm_copy_latency = 4;    // latency of an SPM-to-SPM DMA
  uint32_t dma_bytes_per_cycle = 16;
  uint32_t dma_queue_depth = 8;
  uint32_t vector_lanes = 8;        // int32 elements per cycle
  uint32_t vector_latency = 2;      // pipeline drain after the last beat
};

struct CycleStats {
  uint64_t cycles = 0;
  uint64_t instructions = 0;
  uint64_t macs = 0;           // useful multiply-accumulates (m * k * n per matmul)
  uint64_t pe_ops = 0;         // MACs the array performed, counting int16 passes
  uint64_t matrix_busy = 0;    // cycles the array was loading weights or streaming
  uint64_t matrix_weight_load = 0;
  uint64_t matrix_bank_stalls = 0;
  uint64_t vector_busy = 0;
  uint64_t vector_bank_stalls = 0;
  uint64_t dma_busy = 0;
  uint64_t dma_bank_stalls = 0;
  uint64_t dma_bytes = 0;
  uint64_t core_wait_dma = 0;     // core stalled on LOAD/STORE/SYNC or a full DMA queue
  uint64_t core_wait_compute = 0; // core stalled on MATMUL or a vector instruction

  // Useful PE work divided by what 64 PEs could do over the whole run.
  double array_utilization() const;
  // The same, counting only cycles where the array had a MATMUL to run.
  double array_active_utilization() const;
  std::string to_json() const;
  std::string to_text() const;
};

// Collects Chrome trace events (chrome://tracing or ui.perfetto.dev). One
// "microsecond" in the viewer is one cycle.
class Trace {
 public:
  enum Lane : int { kCore = 0, kDma = 1, kMatrix = 2, kVector = 3 };
  void add(Lane lane, std::string name, uint64_t start, uint64_t duration,
           std::string args_json = "{}");
  void counter(std::string name, uint64_t time, double value);
  std::string to_json() const;
  bool empty() const { return events_.empty(); }

 private:
  std::vector<std::string> events_;
};

// One cycle's worth of scratchpad word accesses for a unit. Accesses that do
// not get a port this cycle stay pending; the unit waits until all are served.
struct Beat {
  struct Access {
    uint16_t bank;
    bool write;
  };
  std::vector<Access> pending;
  bool done() const { return pending.empty(); }
};

class BankArbiter {
 public:
  explicit BankArbiter(const TimingConfig& config);
  void new_cycle();
  // Adds word accesses covering [addr, addr + length) when addr is in the SPM.
  void add_range(Beat& beat, uint32_t addr, uint32_t length, bool write) const;
  // Grants whatever ports are free. Returns true once the beat is complete.
  bool serve(Beat& beat);

 private:
  const TimingConfig& config_;
  std::vector<uint8_t> read_busy_;
  std::vector<uint8_t> write_busy_;
};

class CycleSim {
 public:
  CycleSim(Memory& memory, TimingConfig config = {});

  // Runs until HALT. Throws SimError on a bad instruction, on a data hazard
  // with an in-flight DMA (a missing SYNC), or past max_cycles.
  CycleStats run(const std::vector<Instr>& program, uint64_t max_cycles = 1ULL << 34);

  // Records Chrome trace events during run(). Off by default.
  void enable_trace() { trace_enabled_ = true; }
  const Trace& trace() const { return trace_; }

 private:
  struct DmaJob {
    Instr instr;
    size_t pc;
    uint64_t start_cycle = 0;
    uint32_t latency_left = 0;
    uint32_t row = 0;
    uint32_t col = 0;
    bool started = false;
    Beat beat;
    uint32_t beat_bytes = 0;
  };

  struct MatrixJob {
    Instr instr;
    size_t pc;
    uint64_t start_cycle = 0;
    uint64_t phase_start = 0;
    int pass = 0;     // int16 runs four int8 passes
    int passes = 1;
    bool loading_weights = true;
    uint32_t step = 0;  // weight row, or stream cycle
    Beat beat;
    bool beat_built = false;
    // PE state: stationary weight, input moving right, partial sum moving down.
    std::array<std::array<int32_t, kArrayDim>, kArrayDim> weight{};
    std::array<std::array<int32_t, kArrayDim>, kArrayDim> a_reg{};
    std::array<std::array<int32_t, kArrayDim>, kArrayDim> psum{};
    std::vector<std::array<int32_t, kArrayDim>> a_rows;   // this pass's input rows
    std::vector<std::array<int64_t, kArrayDim>> result;   // combined over passes
  };

  struct VectorJob {
    Instr instr;
    size_t pc;
    uint64_t start_cycle = 0;
    uint32_t row = 0;
    uint32_t col = 0;
    uint32_t drain_left = 0;
    Beat beat;
    bool beat_built = false;
  };

  void tick_dma();
  void tick_matrix();
  void tick_vector();
  bool core_step(const std::vector<Instr>& program);

  void push_dma(const Instr& instr);
  void start_matrix(const Instr& instr, size_t pc);
  void matrix_load_pass_weights(MatrixJob& job);
  void matrix_grid_step(MatrixJob& job);
  void matrix_write_row(MatrixJob& job, uint32_t m);
  void check_hazards(const Instr& instr, size_t pc) const;

  Memory& memory_;
  TimingConfig config_;
  BankArbiter arbiter_;
  CycleStats stats_;
  Trace trace_;
  bool trace_enabled_ = false;
  uint64_t cycle_ = 0;

  std::deque<DmaJob> dma_queue_;
  std::optional<MatrixJob> matrix_;
  std::optional<VectorJob> vector_;

  size_t pc_ = 0;
  bool halted_ = false;
  enum class Wait { kNone, kDma, kMatrix, kVector };
  Wait wait_ = Wait::kNone;
  uint64_t issue_cycle_ = 0;
};

}  // namespace accel
