// C ABI over accel::Device for the Python front end (ctypes). Every call
// returns 0 on success or -1 with a message in accel_last_error().
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

#include "isa.hpp"
#include "runtime.hpp"

struct accel_device {
  std::unique_ptr<accel::Device> device;
  std::string error;
};

namespace {

template <typename Fn>
int guarded(accel_device* handle, Fn&& fn) {
  if (handle == nullptr) return -1;
  try {
    fn(*handle->device);
    handle->error.clear();
    return 0;
  } catch (const std::bad_alloc&) {
    handle->error = "out of device memory";
  } catch (const std::exception& error) {
    handle->error = error.what();
  }
  return -1;
}

}  // namespace

extern "C" {

accel_device* accel_device_create(int cycle_mode, uint32_t dram_mib) {
  try {
    auto* handle = new accel_device;
    const uint32_t dram = dram_mib == 0 ? accel::kDefaultDramBytes : dram_mib << 20;
    handle->device = std::make_unique<accel::Device>(
        cycle_mode != 0 ? accel::SimMode::kCycle : accel::SimMode::kFunctional,
        accel::TimingConfig{}, dram);
    return handle;
  } catch (...) {
    return nullptr;
  }
}

void accel_device_destroy(accel_device* handle) { delete handle; }

const char* accel_last_error(accel_device* handle) {
  return handle == nullptr ? "null device" : handle->error.c_str();
}

int accel_alloc(accel_device* handle, uint64_t bytes, uint32_t* out_addr) {
  return guarded(handle,
                 [&](accel::Device& device) { *out_addr = device.alloc(bytes); });
}

int accel_free(accel_device* handle, uint32_t addr) {
  return guarded(handle, [&](accel::Device& device) { device.free(addr); });
}

int accel_write(accel_device* handle, uint32_t addr, const void* data, uint64_t bytes) {
  return guarded(handle, [&](accel::Device& device) {
    device.write(addr, {static_cast<const uint8_t*>(data), static_cast<size_t>(bytes)});
  });
}

int accel_read(accel_device* handle, uint32_t addr, void* data, uint64_t bytes) {
  return guarded(handle, [&](accel::Device& device) {
    device.read(addr, {static_cast<uint8_t*>(data), static_cast<size_t>(bytes)});
  });
}

int accel_launch(accel_device* handle, const void* program, uint64_t bytes,
                 const char* trace_path, uint64_t* out_launch) {
  return guarded(handle, [&](accel::Device& device) {
    auto instrs = accel::decode_program(
        {static_cast<const uint8_t*>(program), static_cast<size_t>(bytes)});
    *out_launch = device.launch(std::move(instrs), trace_path ? trace_path : "");
  });
}

// Writes the launch's statistics as JSON into stats_json (NUL-terminated).
int accel_wait(accel_device* handle, uint64_t launch, char* stats_json,
               uint64_t capacity) {
  return guarded(handle, [&](accel::Device& device) {
    const auto result = device.wait(launch);
    if (!result.ok) throw std::runtime_error(result.error);
    const auto json = result.stats_json();
    if (stats_json != nullptr && capacity > 0) {
      const size_t length =
          std::min<size_t>(json.size(), static_cast<size_t>(capacity) - 1);
      std::memcpy(stats_json, json.data(), length);
      stats_json[length] = '\0';
    }
  });
}

}  // extern "C"
