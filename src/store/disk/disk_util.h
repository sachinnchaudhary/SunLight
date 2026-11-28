#pragma once

// Small POSIX helpers shared by the disk backends.

#include <cstddef>
#include <cstdint>
#include <string>

#include "common/status.h"

namespace sunlight::store::disk {

// CRC-32C (Castagnoli), software table version. Detects torn/bit-rotted data.
uint32_t Crc32c(const void* data, size_t len, uint32_t crc = 0);

// Exclusive ownership of a directory for the life of the object: an flock on
// <dir>/.sunlight.lock. A second live owner (any process) fails to acquire.
class DirLock {
 public:
  DirLock() = default;
  ~DirLock();
  DirLock(const DirLock&) = delete;
  DirLock& operator=(const DirLock&) = delete;
  Status Acquire(const std::string& dir);  // also creates dir if missing

 private:
  int fd_ = -1;
};

// Loop until everything is written / read (both retry on EINTR).
bool WriteFully(int fd, const void* data, size_t len);
bool PwriteFully(int fd, const void* data, size_t len, uint64_t offset);
bool PreadFully(int fd, void* data, size_t len, uint64_t offset);
// fsync a directory so a rename/unlink in it is durable.
void FsyncDir(const std::string& dir);
// Unique temp-file suffix (pid + counter): crash leftovers are recognizable.
std::string TempSuffix();
inline bool IsTempName(const std::string& name) { return name.find(".tmp.") != std::string::npos; }

}  // namespace sunlight::store::disk
