#include "runtime.hpp"

#include <algorithm>
#include <new>
#include <stdexcept>

#include "program_io.hpp"

namespace accel {

namespace {
// Keep address 0 out of the heap so it can mean "no buffer".
constexpr uint32_t kHeapStart = 0x1000;
}  // namespace

DramAllocator::DramAllocator(uint32_t base, uint32_t bytes) {
  if (bytes > kHeapStart) free_[base + kHeapStart] = bytes - kHeapStart;
}

uint32_t DramAllocator::allocate(uint64_t bytes, uint32_t alignment) {
  if (bytes == 0) bytes = 1;
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    throw std::invalid_argument("alignment must be a power of two");
  }
  for (auto it = free_.begin(); it != free_.end(); ++it) {
    const uint64_t start = it->first;
    const uint64_t aligned =
        (start + alignment - 1) & ~static_cast<uint64_t>(alignment - 1);
    const uint64_t needed = aligned - start + bytes;
    if (needed > it->second) continue;
    const uint64_t remaining = it->second - needed;
    free_.erase(it);
    if (remaining > 0) free_[static_cast<uint32_t>(start + needed)] = remaining;
    used_[static_cast<uint32_t>(start)] = needed;
    slack_[static_cast<uint32_t>(aligned)] = static_cast<uint32_t>(start);
    return static_cast<uint32_t>(aligned);
  }
  throw std::bad_alloc();
}

void DramAllocator::release(uint32_t addr) {
  const auto slack = slack_.find(addr);
  if (slack == slack_.end()) {
    throw std::invalid_argument("free of an address that was not allocated");
  }
  const uint32_t start = slack->second;
  slack_.erase(slack);
  uint64_t size = used_.at(start);
  used_.erase(start);
  uint32_t block = start;
  // Merge with the next free block, then with the previous one.
  if (const auto next = free_.find(static_cast<uint32_t>(block + size));
      next != free_.end()) {
    size += next->second;
    free_.erase(next);
  }
  if (auto after = free_.lower_bound(block); after != free_.begin()) {
    auto before = std::prev(after);
    if (before->first + before->second == block) {
      block = before->first;
      size += before->second;
      free_.erase(before);
    }
  }
  free_[block] = size;
}

uint64_t DramAllocator::bytes_free() const {
  uint64_t total = 0;
  for (const auto& [addr, size] : free_) total += size;
  return total;
}

std::string LaunchResult::stats_json() const {
  if (!ok) return "{}";
  if (cycle.cycles > 0) return cycle.to_json();
  return "{\"instructions\":" + std::to_string(functional.instructions) +
         ",\"macs\":" + std::to_string(functional.macs) +
         ",\"bytes_copied\":" + std::to_string(functional.bytes_copied) + "}";
}

Device::Device(SimMode mode, TimingConfig config, uint32_t dram_bytes)
    : mode_(mode),
      config_(config),
      memory_(dram_bytes, kDefaultSpmBytes),
      allocator_(kDramBase, dram_bytes),
      worker_([this] { worker_loop(); }) {}

Device::~Device() {
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  changed_.notify_all();
  worker_.join();
}

uint32_t Device::alloc(uint64_t bytes, uint32_t alignment) {
  std::lock_guard lock(mutex_);
  return allocator_.allocate(bytes, alignment);
}

void Device::free(uint32_t addr) {
  std::lock_guard lock(mutex_);
  allocator_.release(addr);
}

void Device::write(uint32_t addr, std::span<const uint8_t> data) {
  synchronize();
  std::lock_guard lock(mutex_);
  memory_.write(addr, data);
}

void Device::read(uint32_t addr, std::span<uint8_t> out) {
  synchronize();
  std::lock_guard lock(mutex_);
  const auto source = memory_.bytes(addr, out.size());
  std::copy(source.begin(), source.end(), out.begin());
}

uint64_t Device::launch(std::vector<Instr> program, std::string trace_path) {
  uint64_t handle = 0;
  {
    std::lock_guard lock(mutex_);
    handle = next_handle_++;
    queue_.push_back(Job{handle, std::move(program), std::move(trace_path)});
  }
  changed_.notify_all();
  return handle;
}

LaunchResult Device::wait(uint64_t handle) {
  std::unique_lock lock(mutex_);
  if (handle == 0 || handle >= next_handle_) {
    throw std::invalid_argument("unknown launch handle");
  }
  changed_.wait(lock, [&] { return done_.contains(handle); });
  LaunchResult result = std::move(done_.at(handle));
  done_.erase(handle);
  return result;
}

void Device::synchronize() {
  std::unique_lock lock(mutex_);
  changed_.wait(lock, [&] { return queue_.empty() && running_ == 0; });
}

void Device::worker_loop() {
  for (;;) {
    Job job;
    {
      std::unique_lock lock(mutex_);
      changed_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
      if (queue_.empty()) return;  // stopping with nothing left to run
      job = std::move(queue_.front());
      queue_.pop_front();
      running_ = job.handle;
    }
    // Host copies wait for running_ == 0, so memory_ is the device's alone here.
    LaunchResult result;
    try {
      if (mode_ == SimMode::kCycle) {
        CycleSim sim(memory_, config_);
        if (!job.trace_path.empty()) sim.enable_trace();
        result.cycle = sim.run(job.program);
        if (!job.trace_path.empty()) {
          const auto json = sim.trace().to_json();
          write_file(job.trace_path, std::vector<uint8_t>(json.begin(), json.end()));
        }
      } else {
        result.functional = FunctionalSim(memory_).run(job.program);
      }
      result.ok = true;
    } catch (const std::exception& error) {
      result.error = error.what();
    }
    {
      std::lock_guard lock(mutex_);
      done_[job.handle] = std::move(result);
      running_ = 0;
    }
    changed_.notify_all();
  }
}

}  // namespace accel
