#include "trajectory/node/segment.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <new>

namespace sunlight::trajectory::node {

namespace {
Status Errno(const std::string& what) {
  return Status::Internal(what + ": " + std::strerror(errno));
}
}  // namespace

std::string ChannelName(const std::string& node, uint32_t client) {
  return "/sunlight." + node + ".c" + std::to_string(client);
}

Status Segment::Create(const std::string& name, std::unique_ptr<Segment>* out) {
  shm_unlink(name.c_str());  // a leftover from a crashed run
  const int fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
  if (fd < 0) return Errno("shm_open " + name);
  if (ftruncate(fd, sizeof(Channel)) != 0) {
    close(fd);
    shm_unlink(name.c_str());
    return Errno("ftruncate " + name);
  }
  void* p = mmap(nullptr, sizeof(Channel), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) {
    shm_unlink(name.c_str());
    return Errno("mmap " + name);
  }
  out->reset(new Segment(name, new (p) Channel(), /*owner=*/true));
  return Status::OK();
}

Status Segment::Open(const std::string& name, std::unique_ptr<Segment>* out) {
  const int fd = shm_open(name.c_str(), O_RDWR, 0600);
  if (fd < 0) return Status::NotFound("no node daemon channel " + name + " (start the daemon first)");
  void* p = mmap(nullptr, sizeof(Channel), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return Errno("mmap " + name);
  out->reset(new Segment(name, static_cast<Channel*>(p), /*owner=*/false));
  return Status::OK();
}

Segment::~Segment() {
  munmap(chan_, sizeof(Channel));
  if (owner_) shm_unlink(name_.c_str());
}

}  // namespace sunlight::trajectory::node  

