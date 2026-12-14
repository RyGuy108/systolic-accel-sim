#include "memory.hpp"

#include <algorithm>
#include <sstream>

namespace accel {

std::string to_hex(uint32_t value) {
  std::ostringstream out;
  out << "0x" << std::hex << value;
  return out.str();
}

Memory::Memory(uint32_t dram_bytes, uint32_t spm_bytes)
    : dram_(dram_bytes, 0), spm_(spm_bytes, 0) {}

Region Memory::region_of(uint32_t addr) const {
  if (addr >= kSpmBase && addr - kSpmBase < spm_.size()) return Region::kSpm;
  if (addr - kDramBase < dram_.size()) return Region::kDram;
  throw MemoryError("address " + to_hex(addr) + " is not mapped");
}

std::span<const uint8_t> Memory::bytes(uint32_t addr, size_t length) const {
  return const_cast<Memory*>(this)->bytes(addr, length);
}

std::span<uint8_t> Memory::bytes(uint32_t addr, size_t length) {
  const Region region = region_of(addr);
  std::vector<uint8_t>& backing = region == Region::kSpm ? spm_ : dram_;
  const size_t offset = addr - (region == Region::kSpm ? kSpmBase : kDramBase);
  if (length > backing.size() - offset) {
    throw MemoryError("access of " + std::to_string(length) + " bytes at " +
                      to_hex(addr) + " runs past the end of " +
                      (region == Region::kSpm ? "the scratchpad" : "DRAM"));
  }
  return std::span<uint8_t>(backing.data() + offset, length);
}

Region Memory::check_2d(uint32_t addr, uint32_t rows, uint32_t row_bytes,
                        uint32_t pitch) const {
  const Region region = region_of(addr);
  if (rows == 0 || row_bytes == 0) return region;
  const uint64_t last = static_cast<uint64_t>(addr) +
                        static_cast<uint64_t>(rows - 1) * pitch + row_bytes;
  if (last > UINT32_MAX + 1ULL) {
    throw MemoryError("2D access at " + to_hex(addr) + " wraps the address space");
  }
  const uint32_t last_byte = static_cast<uint32_t>(last - 1);
  if (region_of(last_byte) != region) {
    throw MemoryError("2D access at " + to_hex(addr) + " crosses a region boundary");
  }
  return region;
}

void Memory::write(uint32_t addr, std::span<const uint8_t> data) {
  auto target = bytes(addr, data.size());
  std::copy(data.begin(), data.end(), target.begin());
}

std::vector<uint8_t> Memory::read(uint32_t addr, size_t length) const {
  auto source = bytes(addr, length);
  return {source.begin(), source.end()};
}

}  // namespace accel
