#include "cycle.hpp"

#include <algorithm>
#include <exception>
#include <sstream>

#include "ops.hpp"

namespace accel {
namespace {

constexpr uint32_t kDim = kArrayDim;
// Cycles from the first input row entering the array to the last output row
// leaving it: inputs are skewed by up to kDim - 1 cycles on the way in, partial
// sums take kDim cycles to fall through a column, outputs are de-skewed and
// written one cycle later. Stream length is m + kStreamOverhead.
constexpr uint32_t kStreamOverhead = 2 * kDim - 1;

struct Span {
  uint64_t begin;
  uint64_t end;
  bool overlaps(const Span& other) const {
    return begin < other.end && other.begin < end;
  }
};

Span span_2d(uint32_t addr, uint32_t rows, uint32_t row_bytes, uint32_t pitch) {
  const uint64_t end =
      static_cast<uint64_t>(addr) + static_cast<uint64_t>(rows - 1) * pitch + row_bytes;
  return {addr, end};
}

std::string json_args(size_t pc, const std::string& extra = "") {
  std::string args = "{\"pc\":" + std::to_string(pc);
  if (!extra.empty()) args += "," + extra;
  return args + "}";
}

// int16 operands run as four passes of the 8-bit array: x = hi * 256 + lo,
// where lo is the unsigned low byte and hi the signed high byte. Each pass
// multiplies one part of A by one part of W and is shifted into place.
struct PassPlan {
  bool a_high;
  bool w_high;
  int shift;
};
constexpr std::array<PassPlan, 4> kInt16Passes = {
    PassPlan{false, false, 0}, PassPlan{false, true, 8}, PassPlan{true, false, 8},
    PassPlan{true, true, 16}};

int32_t operand_part(int32_t value, DType type, bool high) {
  if (type == DType::kI8) return value;
  return high ? (value >> 8) : (value & 0xFF);
}

}  // namespace

double CycleStats::array_utilization() const {
  return cycles == 0 ? 0.0
                     : static_cast<double>(pe_ops) /
                           (static_cast<double>(kDim * kDim) * static_cast<double>(cycles));
}

double CycleStats::array_active_utilization() const {
  return matrix_busy == 0 ? 0.0
                          : static_cast<double>(pe_ops) /
                                (static_cast<double>(kDim * kDim) *
                                 static_cast<double>(matrix_busy));
}

std::string CycleStats::to_json() const {
  std::ostringstream out;
  out << "{\"cycles\":" << cycles << ",\"instructions\":" << instructions
      << ",\"macs\":" << macs << ",\"pe_ops\":" << pe_ops
      << ",\"matrix_busy\":" << matrix_busy
      << ",\"matrix_weight_load\":" << matrix_weight_load
      << ",\"matrix_bank_stalls\":" << matrix_bank_stalls
      << ",\"vector_busy\":" << vector_busy
      << ",\"vector_bank_stalls\":" << vector_bank_stalls << ",\"dma_busy\":" << dma_busy
      << ",\"dma_bank_stalls\":" << dma_bank_stalls << ",\"dma_bytes\":" << dma_bytes
      << ",\"core_wait_dma\":" << core_wait_dma
      << ",\"core_wait_compute\":" << core_wait_compute
      << ",\"array_utilization\":" << array_utilization()
      << ",\"array_active_utilization\":" << array_active_utilization() << "}";
  return out.str();
}

std::string CycleStats::to_text() const {
  std::ostringstream out;
  auto percent = [](double value) {
    std::ostringstream text;
    text.precision(1);
    text << std::fixed << value * 100.0 << '%';
    return text.str();
  };
  out << "cycles " << cycles << "\ninstructions " << instructions << "\nmacs " << macs
      << "\narray_utilization " << percent(array_utilization())
      << "\narray_active_utilization " << percent(array_active_utilization())
      << "\nmatrix_busy " << matrix_busy << " (weight load " << matrix_weight_load
      << ", bank stalls " << matrix_bank_stalls << ")"
      << "\nvector_busy " << vector_busy << " (bank stalls " << vector_bank_stalls << ")"
      << "\ndma_busy " << dma_busy << " (bank stalls " << dma_bank_stalls << ", "
      << dma_bytes << " bytes)"
      << "\ncore_wait_dma " << core_wait_dma << "\ncore_wait_compute "
      << core_wait_compute << '\n';
  return out.str();
}

void Trace::add(Lane lane, std::string name, uint64_t start, uint64_t duration,
                std::string args_json) {
  std::ostringstream out;
  out << "{\"name\":\"" << name << "\",\"ph\":\"X\",\"pid\":1,\"tid\":" << lane
      << ",\"ts\":" << start << ",\"dur\":" << duration << ",\"args\":" << args_json << "}";
  events_.push_back(out.str());
}

void Trace::counter(std::string name, uint64_t time, double value) {
  std::ostringstream out;
  out << "{\"name\":\"" << name << "\",\"ph\":\"C\",\"pid\":1,\"ts\":" << time
      << ",\"args\":{\"value\":" << value << "}}";
  events_.push_back(out.str());
}

std::string Trace::to_json() const {
  std::ostringstream out;
  out << "{\"displayTimeUnit\":\"ns\",\"otherData\":{\"time_unit\":\"1 us = 1 cycle\"},"
         "\"traceEvents\":[";
  const char* names[] = {"core", "dma", "systolic array", "vector unit"};
  for (int lane = 0; lane < 4; ++lane) {
    out << "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":" << lane
        << ",\"args\":{\"name\":\"" << names[lane] << "\"}},";
    out << "{\"name\":\"thread_sort_index\",\"ph\":\"M\",\"pid\":1,\"tid\":" << lane
        << ",\"args\":{\"sort_index\":" << lane << "}},";
  }
  out << "{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":1,\"args\":{\"name\":"
         "\"accelerator\"}}";
  for (const auto& event : events_) out << ",\n" << event;
  out << "]}\n";
  return out.str();
}

BankArbiter::BankArbiter(const TimingConfig& config)
    : config_(config), read_busy_(config.spm_banks), write_busy_(config.spm_banks) {}

void BankArbiter::new_cycle() {
  std::fill(read_busy_.begin(), read_busy_.end(), 0);
  std::fill(write_busy_.begin(), write_busy_.end(), 0);
}

void BankArbiter::add_range(Beat& beat, uint32_t addr, uint32_t length, bool write) const {
  if (length == 0 || addr < kSpmBase) return;
  const uint32_t offset = addr - kSpmBase;
  const uint32_t first = offset / config_.bank_word_bytes;
  const uint32_t last = (offset + length - 1) / config_.bank_word_bytes;
  for (uint32_t word = first; word <= last; ++word) {
    beat.pending.push_back({static_cast<uint16_t>(word % config_.spm_banks), write});
  }
}

bool BankArbiter::serve(Beat& beat) {
  auto& pending = beat.pending;
  pending.erase(std::remove_if(pending.begin(), pending.end(),
                               [this](const Beat::Access& access) {
                                 auto& busy = access.write ? write_busy_ : read_busy_;
                                 if (busy[access.bank] != 0) return false;
                                 busy[access.bank] = 1;
                                 return true;
                               }),
                pending.end());
  return pending.empty();
}

CycleSim::CycleSim(Memory& memory, TimingConfig config)
    : memory_(memory), config_(config), arbiter_(config_) {}

void CycleSim::check_hazards(const Instr& instr, size_t pc) const {
  if (dma_queue_.empty()) return;
  std::vector<Span> reads;
  std::vector<Span> writes;
  const auto in_size = static_cast<uint32_t>(dtype_size(instr.in_type));
  if (instr.op == Opcode::kMatmul) {
    const auto out_size = static_cast<uint32_t>(
        dtype_size(instr.has(flag::kRequant) ? instr.out_type : DType::kI32));
    reads.push_back(span_2d(instr.src0, instr.rows, instr.k * in_size, instr.src0_pitch()));
    reads.push_back(span_2d(instr.src1, instr.k, kDim * in_size, instr.src1_pitch()));
    if (instr.has(flag::kBias)) reads.push_back(span_2d(instr.bias, 1, instr.n * 4, 0));
    const Span out = span_2d(instr.dst, instr.rows, instr.n * out_size, instr.dst_pitch());
    writes.push_back(out);
    if (instr.has(flag::kAccumulate)) reads.push_back(out);
  } else {
    const auto out_size = static_cast<uint32_t>(
        dtype_size(instr.op == Opcode::kRequant ? instr.out_type : DType::kI32));
    reads.push_back(span_2d(instr.src0, instr.rows, instr.cols * 4, instr.src0_pitch()));
    if (instr.op == Opcode::kAdd) {
      const uint32_t rows = instr.has(flag::kBroadcast) ? 1 : instr.rows;
      reads.push_back(span_2d(instr.src1, rows, instr.cols * 4, instr.src1_pitch()));
    }
    writes.push_back(span_2d(instr.dst, instr.rows, instr.cols * out_size,
                             instr.dst_pitch()));
  }
  for (const auto& job : dma_queue_) {
    const Instr& copy = job.instr;
    const Span dma_dst = span_2d(copy.dst, copy.rows, copy.cols, copy.dst_pitch());
    const Span dma_src = span_2d(copy.src0, copy.rows, copy.cols, copy.src0_pitch());
    bool hazard = false;
    for (const auto& read : reads) hazard = hazard || read.overlaps(dma_dst);
    for (const auto& write : writes) {
      hazard = hazard || write.overlaps(dma_dst) || write.overlaps(dma_src);
    }
    if (hazard) {
      throw SimError(pc, std::string(opcode_name(instr.op)) +
                             " touches memory that the dma issued at pc " +
                             std::to_string(job.pc) +
                             " is still copying (missing sync?)");
    }
  }
}

void CycleSim::tick_dma() {
  if (dma_queue_.empty()) return;
  DmaJob& job = dma_queue_.front();
  const Instr& copy = job.instr;
  ++stats_.dma_busy;
  if (!job.started) {
    job.started = true;
    job.start_cycle = cycle_;
    const bool touches_dram = memory_.region_of(copy.dst) == Region::kDram ||
                              memory_.region_of(copy.src0) == Region::kDram;
    job.latency_left = touches_dram ? config_.dram_latency : config_.spm_copy_latency;
  }
  if (job.latency_left > 0) {
    --job.latency_left;
    return;
  }
  if (job.beat.done() && job.beat_bytes == 0) {
    job.beat_bytes = std::min(config_.dma_bytes_per_cycle, copy.cols - job.col);
    arbiter_.add_range(job.beat, copy.src0 + job.row * copy.src0_pitch() + job.col,
                       job.beat_bytes, false);
    arbiter_.add_range(job.beat, copy.dst + job.row * copy.dst_pitch() + job.col,
                       job.beat_bytes, true);
  }
  if (!arbiter_.serve(job.beat)) {
    ++stats_.dma_bank_stalls;
    return;
  }
  job.col += job.beat_bytes;
  job.beat_bytes = 0;
  if (job.col == copy.cols) {
    job.col = 0;
    ++job.row;
  }
  if (job.row == copy.rows) {
    execute_copy(copy, memory_);
    const uint64_t bytes = static_cast<uint64_t>(copy.rows) * copy.cols;
    stats_.dma_bytes += bytes;
    if (trace_enabled_) {
      trace_.add(Trace::kDma, std::string(opcode_name(copy.op)), job.start_cycle,
                 cycle_ - job.start_cycle + 1,
                 json_args(job.pc, "\"bytes\":" + std::to_string(bytes)));
    }
    dma_queue_.pop_front();
  }
}

void CycleSim::start_matrix(const Instr& instr, size_t pc) {
  MatrixJob job;
  job.instr = instr;
  job.pc = pc;
  job.start_cycle = cycle_ + 1;
  job.phase_start = cycle_ + 1;
  job.passes = instr.in_type == DType::kI16 ? 4 : 1;
  job.result.assign(instr.rows, {});
  matrix_ = std::move(job);
}

void CycleSim::matrix_load_pass_weights(MatrixJob& job) {
  const Instr& instr = job.instr;
  const uint32_t row = job.step;
  const size_t in_size = dtype_size(instr.in_type);
  const bool high = kInt16Passes[static_cast<size_t>(job.pass)].w_high;
  for (uint32_t col = 0; col < kDim; ++col) {
    int32_t value = 0;
    if (row < instr.k && col < instr.n) {
      const uint32_t addr = instr.src1 + row * instr.src1_pitch() +
                            col * static_cast<uint32_t>(in_size);
      value = operand_part(load_element(memory_.bytes(addr, in_size).data(), instr.in_type),
                           instr.in_type, high);
    }
    job.weight[row][col] = value;
  }
}

void CycleSim::matrix_grid_step(MatrixJob& job) {
  const Instr& instr = job.instr;
  const uint32_t t = job.step;
  const auto& plan = kInt16Passes[static_cast<size_t>(job.pass)];
  // Update from the bottom-right corner so every PE still sees its
  // neighbours' values from the previous cycle, as registers would.
  for (uint32_t r = kDim; r-- > 0;) {
    for (uint32_t c = kDim; c-- > 0;) {
      int32_t a_in = 0;
      if (c == 0) {
        // Row r of the array is fed A[t - r][r]: the input skew.
        if (t >= r && t - r < instr.rows && r < instr.k) a_in = job.a_rows[t - r][r];
      } else {
        a_in = job.a_reg[r][c - 1];
      }
      const int32_t p_in = r == 0 ? 0 : job.psum[r - 1][c];
      job.a_reg[r][c] = a_in;
      job.psum[r][c] = static_cast<int32_t>(static_cast<uint32_t>(p_in) +
                                            static_cast<uint32_t>(a_in * job.weight[r][c]));
    }
  }
  // Column c's bottom PE now holds the finished dot product for row
  // m = t - (kDim - 1) - c.
  for (uint32_t c = 0; c < instr.n; ++c) {
    const int64_t m = static_cast<int64_t>(t) - (kDim - 1) - c;
    if (m >= 0 && m < instr.rows) {
      job.result[static_cast<size_t>(m)][c] +=
          static_cast<int64_t>(job.psum[kDim - 1][c]) * (int64_t{1} << plan.shift);
    }
  }
}

void CycleSim::matrix_write_row(MatrixJob& job, uint32_t m) {
  const Instr& instr = job.instr;
  const DType out_type = instr.has(flag::kRequant) ? instr.out_type : DType::kI32;
  const size_t out_size = dtype_size(out_type);
  auto row = memory_.bytes(instr.dst + m * instr.dst_pitch(), instr.n * out_size);
  for (uint32_t j = 0; j < instr.n; ++j) {
    auto acc = static_cast<int32_t>(static_cast<uint32_t>(job.result[m][j]));
    if (instr.has(flag::kAccumulate)) {
      acc = static_cast<int32_t>(static_cast<uint32_t>(acc) +
                                 static_cast<uint32_t>(
                                     load_element(row.data() + j * 4, DType::kI32)));
    }
    store_element(row.data() + j * out_size, out_type,
                  matmul_epilogue(instr, memory_, j, acc));
  }
}

void CycleSim::tick_matrix() {
  if (!matrix_) return;
  MatrixJob& job = *matrix_;
  const Instr& instr = job.instr;
  const auto in_size = static_cast<uint32_t>(dtype_size(instr.in_type));
  ++stats_.matrix_busy;

  if (job.loading_weights) {
    ++stats_.matrix_weight_load;
    if (!job.beat_built) {
      if (job.step < instr.k) {
        arbiter_.add_range(job.beat, instr.src1 + job.step * instr.src1_pitch(),
                           kDim * in_size, false);
      }
      job.beat_built = true;
    }
    if (!arbiter_.serve(job.beat)) {
      ++stats_.matrix_bank_stalls;
      return;
    }
    job.beat_built = false;
    matrix_load_pass_weights(job);
    if (++job.step == kDim) {
      if (trace_enabled_) {
        trace_.add(Trace::kMatrix, "load weights", job.phase_start,
                   cycle_ - job.phase_start + 1, json_args(job.pc));
      }
      job.loading_weights = false;
      job.step = 0;
      job.phase_start = cycle_ + 1;
      job.a_reg = {};
      job.psum = {};
      job.a_rows.assign(instr.rows, {});
    }
    return;
  }

  const bool last_pass = job.pass + 1 == job.passes;
  const uint32_t t = job.step;
  const bool reads_a = t < instr.rows;
  const bool writes_c = last_pass && t >= kStreamOverhead && t - kStreamOverhead < instr.rows;
  if (!job.beat_built) {
    if (reads_a) {
      arbiter_.add_range(job.beat, instr.src0 + t * instr.src0_pitch(), instr.k * in_size,
                         false);
    }
    if (writes_c) {
      const uint32_t addr = instr.dst + (t - kStreamOverhead) * instr.dst_pitch();
      const auto out_size = static_cast<uint32_t>(
          dtype_size(instr.has(flag::kRequant) ? instr.out_type : DType::kI32));
      arbiter_.add_range(job.beat, addr, instr.n * out_size, true);
      if (instr.has(flag::kAccumulate)) arbiter_.add_range(job.beat, addr, instr.n * 4, false);
    }
    job.beat_built = true;
  }
  if (!arbiter_.serve(job.beat)) {
    ++stats_.matrix_bank_stalls;  // the whole array holds its registers this cycle
    return;
  }
  job.beat_built = false;

  if (reads_a) {
    const bool high = kInt16Passes[static_cast<size_t>(job.pass)].a_high;
    auto row = memory_.bytes(instr.src0 + t * instr.src0_pitch(), instr.k * in_size);
    for (uint32_t kk = 0; kk < instr.k; ++kk) {
      job.a_rows[t][kk] = operand_part(load_element(row.data() + kk * in_size, instr.in_type),
                                       instr.in_type, high);
    }
  }
  if (writes_c) matrix_write_row(job, t - kStreamOverhead);
  matrix_grid_step(job);

  if (++job.step == instr.rows + kStreamOverhead) {
    if (trace_enabled_) {
      trace_.add(Trace::kMatrix, job.passes > 1 ? "stream (pass " +
                                                      std::to_string(job.pass + 1) + "/4)"
                                                : "stream",
                 job.phase_start, cycle_ - job.phase_start + 1,
                 json_args(job.pc, "\"m\":" + std::to_string(instr.rows)));
    }
    stats_.pe_ops += useful_macs(instr);
    if (last_pass) {
      stats_.macs += useful_macs(instr);
      matrix_.reset();
      return;
    }
    ++job.pass;
    job.loading_weights = true;
    job.step = 0;
    job.phase_start = cycle_ + 1;
  }
}

void CycleSim::tick_vector() {
  if (!vector_) return;
  VectorJob& job = *vector_;
  const Instr& instr = job.instr;
  ++stats_.vector_busy;
  if (job.row < instr.rows) {
    const uint32_t lanes = std::min(config_.vector_lanes, instr.cols - job.col);
    if (!job.beat_built) {
      const auto out_size = static_cast<uint32_t>(
          dtype_size(instr.op == Opcode::kRequant ? instr.out_type : DType::kI32));
      arbiter_.add_range(job.beat, instr.src0 + job.row * instr.src0_pitch() + job.col * 4,
                         lanes * 4, false);
      if (instr.op == Opcode::kAdd) {
        const uint32_t b_row = instr.has(flag::kBroadcast) ? 0 : job.row;
        arbiter_.add_range(job.beat, instr.src1 + b_row * instr.src1_pitch() + job.col * 4,
                           lanes * 4, false);
      }
      arbiter_.add_range(job.beat,
                         instr.dst + job.row * instr.dst_pitch() + job.col * out_size,
                         lanes * out_size, true);
      job.beat_built = true;
    }
    if (!arbiter_.serve(job.beat)) {
      ++stats_.vector_bank_stalls;
      return;
    }
    job.beat_built = false;
    job.col += lanes;
    if (job.col == instr.cols) {
      job.col = 0;
      ++job.row;
    }
    if (job.row == instr.rows) job.drain_left = config_.vector_latency;
    return;
  }
  if (job.drain_left > 0 && --job.drain_left > 0) return;
  execute_vector(instr, memory_);
  if (trace_enabled_) {
    trace_.add(Trace::kVector, std::string(opcode_name(instr.op)), job.start_cycle,
               cycle_ - job.start_cycle + 1, json_args(job.pc));
  }
  vector_.reset();
}

void CycleSim::push_dma(const Instr& instr) {
  DmaJob job;
  job.instr = instr;
  job.pc = pc_;
  dma_queue_.push_back(std::move(job));
}

bool CycleSim::core_step(const std::vector<Instr>& program) {
  if (wait_ != Wait::kNone) {
    const bool ready = (wait_ == Wait::kDma && dma_queue_.empty()) ||
                       (wait_ == Wait::kMatrix && !matrix_) ||
                       (wait_ == Wait::kVector && !vector_);
    if (!ready) {
      (wait_ == Wait::kDma ? stats_.core_wait_dma : stats_.core_wait_compute) += 1;
      return false;
    }
    if (trace_enabled_) {
      trace_.add(Trace::kCore, std::string(opcode_name(program[pc_].op)), issue_cycle_,
                 cycle_ - issue_cycle_ + 1, json_args(pc_));
    }
    wait_ = Wait::kNone;
    ++pc_;
  }

  if (pc_ >= program.size()) throw SimError(pc_, "ran past the end without halt");
  const Instr& instr = program[pc_];
  const bool is_compute = instr.op == Opcode::kMatmul || instr.op == Opcode::kAdd ||
                          instr.op == Opcode::kRelu || instr.op == Opcode::kRequant;
  try {
    validate(instr, memory_);
    if (is_compute) check_hazards(instr, pc_);
  } catch (const SimError&) {
    throw;
  } catch (const std::exception& error) {
    throw SimError(pc_, std::string(opcode_name(instr.op)) + ": " + error.what());
  }

  auto retire_now = [&] {
    if (trace_enabled_) {
      trace_.add(Trace::kCore, std::string(opcode_name(instr.op)), cycle_, 1,
                 json_args(pc_));
    }
    ++stats_.instructions;
    ++pc_;
  };
  issue_cycle_ = cycle_;
  switch (instr.op) {
    case Opcode::kHalt:
      if (!dma_queue_.empty() || matrix_ || vector_) {
        ++stats_.core_wait_dma;
        return false;
      }
      ++stats_.instructions;
      return true;
    case Opcode::kSync:
      if (dma_queue_.empty()) {
        retire_now();
      } else {
        ++stats_.instructions;
        wait_ = Wait::kDma;
      }
      return false;
    case Opcode::kDma:
      if (dma_queue_.size() >= config_.dma_queue_depth) {
        ++stats_.core_wait_dma;
        return false;
      }
      push_dma(instr);
      retire_now();
      return false;
    case Opcode::kLoad:
    case Opcode::kStore:
      push_dma(instr);
      ++stats_.instructions;
      wait_ = Wait::kDma;
      return false;
    case Opcode::kMatmul:
      start_matrix(instr, pc_);
      ++stats_.instructions;
      wait_ = Wait::kMatrix;
      return false;
    case Opcode::kAdd:
    case Opcode::kRelu:
    case Opcode::kRequant:
      vector_.emplace();
      vector_->instr = instr;
      vector_->pc = pc_;
      vector_->start_cycle = cycle_ + 1;
      ++stats_.instructions;
      wait_ = Wait::kVector;
      return false;
  }
  throw SimError(pc_, "unknown opcode");
}

CycleStats CycleSim::run(const std::vector<Instr>& program, uint64_t max_cycles) {
  stats_ = {};
  trace_ = {};
  cycle_ = 0;
  pc_ = 0;
  wait_ = Wait::kNone;
  dma_queue_.clear();
  matrix_.reset();
  vector_.reset();

  for (;; ++cycle_) {
    if (cycle_ >= max_cycles) throw SimError(pc_, "cycle limit reached");
    arbiter_.new_cycle();
    // Priority on scratchpad ports: the array, then the vector unit, then DMA.
    try {
      tick_matrix();
      tick_vector();
      tick_dma();
    } catch (const SimError&) {
      throw;
    } catch (const std::exception& error) {
      throw SimError(pc_, error.what());
    }
    if (core_step(program)) {
      stats_.cycles = cycle_ + 1;
      if (trace_enabled_) trace_.add(Trace::kCore, "halt", cycle_, 1, json_args(pc_));
      return stats_;
    }
  }
}

}  // namespace accel
