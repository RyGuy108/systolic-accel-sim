// Host runtime: allocates device DRAM, copies data in and out, and launches
// programs on a device thread so the host can keep working until it waits.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "cycle.hpp"
#include "functional.hpp"
#include "isa.hpp"
#include "memory.hpp"

namespace accel {

// First-fit allocator over the device's DRAM addresses. Free blocks are kept
// sorted by address and merged with their neighbours on free.
class DramAllocator {
 public:
  DramAllocator(uint32_t base, uint32_t bytes);
  uint32_t allocate(uint64_t bytes, uint32_t alignment = 64);  // throws std::bad_alloc
  void release(uint32_t addr);  // throws on a bad address
  uint64_t bytes_free() const;
  size_t live_allocations() const { return used_.size(); }

 private:
  std::map<uint32_t, uint64_t> free_;   // address -> size
  std::map<uint32_t, uint64_t> used_;   // address -> size (including alignment slack)
  std::map<uint32_t, uint32_t> slack_;  // returned address -> start of its block
};

enum class SimMode { kFunctional, kCycle };

struct LaunchResult {
  bool ok = false;
  std::string error;
  CycleStats cycle;            // filled in cycle mode
  FunctionalStats functional;  // filled in functional mode
  std::string stats_json() const;
};

class Device {
 public:
  explicit Device(SimMode mode = SimMode::kCycle, TimingConfig config = {},
                  uint32_t dram_bytes = kDefaultDramBytes);
  ~Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  uint32_t alloc(uint64_t bytes, uint32_t alignment = 64);
  void free(uint32_t addr);

  // Host copies wait for queued launches first, like a default CUDA stream.
  void write(uint32_t addr, std::span<const uint8_t> data);
  void read(uint32_t addr, std::span<uint8_t> out);

  // Queues a program and returns at once. trace_path (cycle mode) writes a
  // Chrome trace for this launch.
  uint64_t launch(std::vector<Instr> program, std::string trace_path = "");
  // Blocks until that launch finished; each handle can be waited on once.
  LaunchResult wait(uint64_t handle);
  void synchronize();

  SimMode mode() const { return mode_; }

 private:
  struct Job {
    uint64_t handle;
    std::vector<Instr> program;
    std::string trace_path;
  };
  void worker_loop();

  SimMode mode_;
  TimingConfig config_;
  Memory memory_;
  DramAllocator allocator_;

  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<Job> queue_;
  std::map<uint64_t, LaunchResult> done_;
  uint64_t next_handle_ = 1;
  uint64_t running_ = 0;  // handle currently on the device, 0 if idle
  bool stopping_ = false;
  std::thread worker_;
};

}  // namespace accel
