// Address map: off-chip DRAM and the on-chip scratchpad share one 32-bit
// address space so a DMA descriptor can name either side with a plain address.
#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace accel {

inline constexpr uint32_t kDramBase = 0x0000'0000;
inline constexpr uint32_t kSpmBase = 0x8000'0000;
inline constexpr uint32_t kDefaultDramBytes = 64U << 20;  // 64 MiB
inline constexpr uint32_t kDefaultSpmBytes = 256U << 10;  // 256 KiB

enum class Region { kDram, kSpm };

struct MemoryError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class Memory {
 public:
  explicit Memory(uint32_t dram_bytes = kDefaultDramBytes,
                  uint32_t spm_bytes = kDefaultSpmBytes);

  uint32_t dram_bytes() const { return static_cast<uint32_t>(dram_.size()); }
  uint32_t spm_bytes() const { return static_cast<uint32_t>(spm_.size()); }

  // Region that holds addr; throws MemoryError for an unmapped address.
  Region region_of(uint32_t addr) const;

  // Contiguous view of [addr, addr + length). Throws if the range leaves its region.
  std::span<uint8_t> bytes(uint32_t addr, size_t length);
  std::span<const uint8_t> bytes(uint32_t addr, size_t length) const;

  // Checks that every row of a 2D access stays inside one region. Returns its region.
  Region check_2d(uint32_t addr, uint32_t rows, uint32_t row_bytes,
                  uint32_t pitch) const;

  void write(uint32_t addr, std::span<const uint8_t> data);
  std::vector<uint8_t> read(uint32_t addr, size_t length) const;

 private:
  std::vector<uint8_t> dram_;
  std::vector<uint8_t> spm_;
};

std::string to_hex(uint32_t value);

}  // namespace accel
