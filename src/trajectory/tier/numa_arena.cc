#include "trajectory/tier/numa_arena.h"

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <thread>
#include <vector>

namespace sunlight::trajectory {

namespace {

constexpr uint64_t kHugePage = 2ull << 20;
constexpr uint64_t kPage = 4096;
constexpr int kMpolBind = 2;  // MPOL_BIND, from <linux/mempolicy.h>

uint64_t RoundUp(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// "0-23,48-71" -> {0..23, 48..71}
std::vector<int> ParseCpuList(const std::string& s) {
  std::vector<int> cpus;
  std::stringstream in(s);
  std::string part;
  while (std::getline(in, part, ',')) {
    const size_t dash = part.find('-');
    const int lo = std::stoi(part.substr(0, dash));
    const int hi = dash == std::string::npos ? lo : std::stoi(part.substr(dash + 1));
    for (int c = lo; c <= hi; ++c) cpus.push_back(c);
  }
  return cpus;
}

std::vector<int> CpusOfNode(int node) {
  std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
  std::string line;
  if (!f || !std::getline(f, line) || line.empty()) return {};
  return ParseCpuList(line);
}

// Bind [p, p+len) to `node`'s memory. Raw syscall: no libnuma dependency.
bool Bind(void* p, uint64_t len, int node) {
  unsigned long mask[2] = {0, 0};  // nodes 0..127
  if (node < 0 || node >= 128) return false;
  mask[node / 64] = 1ul << (node % 64);
  return syscall(SYS_mbind, p, len, kMpolBind, mask, 129, 0) == 0;
}

// Touch every page from threads running on the node's CPUs, so the kernel
// backs it there (bound or not) and nothing faults later on the hot path.
void FirstTouch(uint8_t* p, uint64_t len, uint64_t step, int node) {
  const std::vector<int> cpus = node >= 0 ? CpusOfNode(node) : std::vector<int>{};
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const size_t n = std::clamp<size_t>(cpus.empty() ? hw : cpus.size(), 1, 16);
  const uint64_t pages = len / step;
  std::vector<std::thread> workers;
  for (size_t t = 0; t < n; ++t) {
    workers.emplace_back([&, t] {
      if (!cpus.empty()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : cpus) CPU_SET(c, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
      }
      for (uint64_t i = t; i < pages; i += n) p[i * step] = 0;
    });
  }
  for (auto& w : workers) w.join();
}

}  // namespace

Status NumaArena::Create(int numa, uint64_t bytes, std::unique_ptr<NumaArena>* out) {
  std::unique_ptr<NumaArena> a(new NumaArena());
  a->numa_ = numa;
  a->size_ = RoundUp(std::max<uint64_t>(bytes, 1), kHugePage);
  // No MAP_NORESERVE: with too few HugePages reserved the map must fail here
  // (and fall back), not SIGBUS later on first touch.
  void* p = mmap(nullptr, a->size_, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
  a->huge_ = p != MAP_FAILED;
  if (!a->huge_) {  // no HugePages reserved: normal pages, ask for THP
    p = mmap(nullptr, a->size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return Status::ResourceExhausted("host arena mmap failed");
    (void)madvise(p, a->size_, MADV_HUGEPAGE);
  }
  a->base_ = static_cast<uint8_t*>(p);
  a->bound_ = numa >= 0 && Bind(p, a->size_, numa);
  FirstTouch(a->base_, a->size_, a->huge_ ? kHugePage : kPage, numa);
  *out = std::move(a);
  return Status::OK();
}

NumaArena::~NumaArena() {
  if (base_ != nullptr) munmap(base_, size_);
}

std::string NumaArena::Describe() const {
  std::string s = std::to_string(size_ >> 20) + " MiB on ";
  s += numa_ < 0 ? "any socket" : "NUMA " + std::to_string(numa_);
  s += huge_ ? ", 2 MB HugePages" : ", normal pages (no HugePages reserved: slower pinning)";
  if (numa_ >= 0 && !bound_) s += ", NOT bound (mbind failed: first-touch placement only)";
  return s;
}

int NumaArena::Nodes() {
  std::ifstream f("/sys/devices/system/node/online");  // e.g. "0-1"
  std::string line;
  if (!f || !std::getline(f, line) || line.empty()) return 1;
  return static_cast<int>(ParseCpuList(line).size());
}

int NumaArena::NodeOfPciDevice(const std::string& bus_id) {
  std::string id = bus_id;
  std::transform(id.begin(), id.end(), id.begin(), [](unsigned char c) { return std::tolower(c); });
  std::ifstream f("/sys/bus/pci/devices/" + id + "/numa_node");
  int node = -1;
  if (!(f >> node)) return -1;
  return node;  // the kernel reports -1 itself on one-socket machines
}

uint64_t NumaArena::MemlockLimit() {
  rlimit r{};
  if (getrlimit(RLIMIT_MEMLOCK, &r) != 0) return 0;
  return r.rlim_cur == RLIM_INFINITY ? UINT64_MAX : static_cast<uint64_t>(r.rlim_cur);
}

}  // namespace sunlight::trajectory
