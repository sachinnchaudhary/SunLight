// transfer_bench: Transfer Engine throughput / latency benchmark.
//
//   transfer_bench --transport=tcp --op=write --block=1M --batch=32 --seconds=5
//
// Two engines in one process: "initiator" sends, "target" receives. With
// --transport=tcp every byte still crosses the loopback TCP stack.
//
// RDMA across two GPU nodes (the real benchmark; needs a metadata server):
//   node0$ store_bench --role=master --meta_port=8080      (also serves metadata)
//   node1$ transfer_bench --transport=rdma --role=target --name=n1 --metadata=<node0>:8080
//              --listen_host=<node1 ip> --dst=cuda:0                 (one line)
//   node0$ transfer_bench --transport=rdma --role=initiator --name=n0 --peer=n1
//              --metadata=<node0>:8080 --listen_host=<node0 ip> --src=cuda:0 --block=4M
// GPU memory (cuda:N) over RDMA = GPUDirect: needs the nvidia_peermem module.
// --role=local (default) runs both ends in one process, looping through the NIC.

#include <csignal>
#include <pthread.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "metadata/metadata_store.h"
#include "metadata/http_metadata_store.h"
#include "transfer/engine.h"
#ifdef SUNLIGHT_WITH_RDMA
#include "transfer/transport/rdma/rdma_transport.h"
#endif
#include "transfer/transport/local/local_transport.h"
#include "transfer/transport/tcp/tcp_transport.h"
#ifdef SUNLIGHT_WITH_CUDA
#include <cuda_runtime_api.h>

#include "transfer/transport/cuda/cuda_transport.h"
#endif

using namespace sunlight;
using namespace sunlight::transfer;
using Clock = std::chrono::steady_clock;  // monotonic: never jumps with NTP

namespace {

struct Options {
  std::string transport = "tcp";  // local | tcp | memcpy | cuda | rdma
  // Two-process mode (rdma/tcp across nodes):
  std::string role = "local";     // local | initiator | target
  std::string name;               // this engine's segment name
  std::string peer;               // initiator: the target's name
  std::string metadata;           // "host:port" of a metadata_server; empty = in-process
  std::string listen_host = "127.0.0.1";  // IP peers reach us on (handshake / TCP)
  std::string nics;               // rdma: comma-separated, empty = all
  std::string src_mem = "host";   // host | pinned | cuda:N   (pinned/cuda need CUDA)
  std::string dst_mem = "host";
  std::string op = "write";       // write | read
  size_t block = 1 << 20;         // bytes per request
  size_t slice = 64 << 10;        // engine slice size
  size_t batch = 32;              // requests per batch
  size_t workers = 4;             // transport worker threads
  double seconds = 5.0;           // measured duration
  double warmup = 1.0;            // unmeasured duration first
};

// "64K" -> 65536, "1M" -> 1048576, "2G", or a plain number.
bool ParseSize(const std::string& s, size_t* out) {
  if (s.empty()) return false;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (end == s.c_str()) return false;
  size_t mult = 1;
  if (*end == 'K' || *end == 'k') mult = 1ull << 10, ++end;
  else if (*end == 'M' || *end == 'm') mult = 1ull << 20, ++end;
  else if (*end == 'G' || *end == 'g') mult = 1ull << 30, ++end;
  if (*end != '\0' || v == 0) return false;
  *out = static_cast<size_t>(v) * mult;
  return true;
}

bool ParseArgs(int argc, char** argv, Options* o) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const size_t eq = arg.find('=');
    if (arg.rfind("--", 0) != 0 || eq == std::string::npos) {
      std::fprintf(stderr, "bad argument: %s\n", arg.c_str());
      return false;
    }
    const std::string key = arg.substr(2, eq - 2);
    const std::string val = arg.substr(eq + 1);
    bool ok = true;
    if (key == "transport") o->transport = val;
    else if (key == "op") o->op = val;
    else if (key == "src") o->src_mem = val;
    else if (key == "dst") o->dst_mem = val;
    else if (key == "block") ok = ParseSize(val, &o->block);
    else if (key == "slice") ok = ParseSize(val, &o->slice);
    else if (key == "batch") ok = ParseSize(val, &o->batch);
    else if (key == "workers") ok = ParseSize(val, &o->workers);
    else if (key == "role") o->role = val;
    else if (key == "name") o->name = val;
    else if (key == "peer") o->peer = val;
    else if (key == "metadata") o->metadata = val;
    else if (key == "listen_host") o->listen_host = val;
    else if (key == "nics") o->nics = val;
    else if (key == "seconds") o->seconds = std::atof(val.c_str());
    else if (key == "warmup") o->warmup = std::atof(val.c_str());
    else {
      std::fprintf(stderr, "unknown option: --%s\n", key.c_str());
      return false;
    }
    if (!ok) {
      std::fprintf(stderr, "bad value for --%s: %s\n", key.c_str(), val.c_str());
      return false;
    }
  }
  if (o->transport != "local" && o->transport != "tcp" && o->transport != "memcpy" &&
      o->transport != "cuda" && o->transport != "rdma") {
    std::fprintf(stderr, "--transport must be local, tcp, memcpy, cuda or rdma\n");
    return false;
  }
#ifndef SUNLIGHT_WITH_RDMA
  if (o->transport == "rdma") {
    std::fprintf(stderr, "built without RDMA (install libibverbs-dev and rebuild)\n");
    return false;
  }
#endif
  if (o->role != "local" && o->role != "initiator" && o->role != "target") {
    std::fprintf(stderr, "--role must be local, initiator or target\n");
    return false;
  }
  if (o->role != "local") {
    if (o->transport != "rdma" && o->transport != "tcp") {
      std::fprintf(stderr, "--role=initiator/target needs --transport=rdma or tcp\n");
      return false;
    }
    if (o->name.empty() || o->metadata.empty() || (o->role == "initiator" && o->peer.empty())) {
      std::fprintf(stderr, "two-process mode needs --name, --metadata (and --peer for initiator)\n");
      return false;
    }
  }
  if (o->op != "write" && o->op != "read") {
    std::fprintf(stderr, "--op must be write or read\n");
    return false;
  }
  return o->seconds > 0;
}

// A benchmark buffer in host, pinned-host, or GPU memory.
class MemBuffer {
 public:
  MemBuffer(const std::string& kind, size_t n, uint8_t fill) : kind_(kind), size_(n) {
    if (kind == "host") {
      host_.assign(n, fill);
      ptr_ = host_.data();
      location_ = "cpu:0";
      return;
    }
#ifdef SUNLIGHT_WITH_CUDA
    if (kind == "pinned") {
      Die(cudaMallocHost(&ptr_, n), "cudaMallocHost");
      std::memset(ptr_, fill, n);
      location_ = "cpu:0";
      return;
    }
    if (kind.rfind("cuda:", 0) == 0) {
      const int dev = std::atoi(kind.c_str() + 5);
      Die(cudaSetDevice(dev), "cudaSetDevice");
      Die(cudaMalloc(&ptr_, n), "cudaMalloc");
      Die(cudaMemset(ptr_, fill, n), "cudaMemset");
      location_ = kind;
      return;
    }
#endif
    std::fprintf(stderr, "unknown or unsupported memory kind: %s\n", kind.c_str());
    std::exit(2);
  }
  ~MemBuffer() {
#ifdef SUNLIGHT_WITH_CUDA
    if (kind_ == "pinned") cudaFreeHost(ptr_);
    if (kind_.rfind("cuda:", 0) == 0) cudaFree(ptr_);
#endif
  }
  MemBuffer(const MemBuffer&) = delete;
  MemBuffer& operator=(const MemBuffer&) = delete;

  uint8_t* data() const { return static_cast<uint8_t*>(ptr_); }
  size_t size() const { return size_; }
  const std::string& location() const { return location_; }
  // Last byte, wherever the memory lives (for the sanity check).
  uint8_t Last() const {
    uint8_t b = 0;
#ifdef SUNLIGHT_WITH_CUDA
    if (kind_.rfind("cuda:", 0) == 0) {
      Die(cudaMemcpy(&b, data() + size_ - 1, 1, cudaMemcpyDeviceToHost), "cudaMemcpy");
      return b;
    }
#endif
    b = data()[size_ - 1];
    return b;
  }

 private:
#ifdef SUNLIGHT_WITH_CUDA
  static void Die(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
      std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(e));
      std::exit(1);
    }
  }
#endif
  std::string kind_;
  size_t size_;
  std::vector<uint8_t> host_;
  void* ptr_ = nullptr;
  std::string location_;
};

std::unique_ptr<Transport> MakeTransport(const Options& o) {
#ifdef SUNLIGHT_WITH_CUDA
  if (o.transport == "cuda") return std::make_unique<CudaTransport>();
#endif
#ifdef SUNLIGHT_WITH_RDMA
  if (o.transport == "rdma") {
    RdmaTransportConfig c;
    c.slice_size = o.slice;
    c.listen_host = o.listen_host;
    for (size_t pos = 0; pos < o.nics.size();) {  // "mlx5_0,mlx5_1" -> list
      const size_t comma = std::min(o.nics.find(',', pos), o.nics.size());
      if (comma > pos) c.devices.push_back(o.nics.substr(pos, comma - pos));
      pos = comma + 1;
    }
    return std::make_unique<RdmaTransport>(c);
  }
#endif
  if (o.transport == "local") {
    return std::make_unique<LocalTransport>(LocalTransportConfig{o.workers});
  }
  TcpTransportConfig c;
  c.num_workers = o.workers;
  c.listen_host = o.listen_host;
  return std::make_unique<TcpTransport>(c);
}

std::unique_ptr<metadata::MetadataStore> MakeStore(const Options& o) {
  if (o.metadata.empty()) return std::make_unique<metadata::InMemoryMetadataStore>();
  return std::make_unique<metadata::HttpMetadataStore>(o.metadata);
}

// Two-process mode: the target tells the initiator where its buffer is.
std::string BenchKey(const std::string& name) { return "sunlight/bench/" + name; }

std::string HumanSize(size_t b) {
  char buf[32];
  if (b >= (1u << 30) && b % (1u << 30) == 0) std::snprintf(buf, sizeof buf, "%zuGiB", b >> 30);
  else if (b >= (1u << 20) && b % (1u << 20) == 0) std::snprintf(buf, sizeof buf, "%zuMiB", b >> 20);
  else if (b >= (1u << 10) && b % (1u << 10) == 0) std::snprintf(buf, sizeof buf, "%zuKiB", b >> 10);
  else std::snprintf(buf, sizeof buf, "%zuB", b);
  return buf;
}

// Percentile of an already-sorted vector (nearest-rank).
double Percentile(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0;
  size_t idx = static_cast<size_t>(p / 100.0 * static_cast<double>(sorted.size()));
  return sorted[std::min(idx, sorted.size() - 1)];
}

void Check(const Status& s, const char* what) {
  if (!s.ok()) {
    std::fprintf(stderr, "%s failed: %s\n", what, s.ToString().c_str());
    if (std::strncmp(what, "register", 8) == 0 && s.message().find("ibv_reg_mr") != std::string::npos) {
      std::fprintf(stderr, "  (GPU memory over RDMA needs GPUDirect: sudo modprobe nvidia_peermem)\n");
    }
    std::exit(1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  if (!ParseArgs(argc, argv, &o)) {
    std::fprintf(stderr,
                 "usage: transfer_bench [--transport=local|tcp|memcpy|cuda|rdma] [--op=write|read] [--block=1M]\n"
                 "                [--src=host|pinned|cuda:N] [--dst=host|pinned|cuda:N]\n"
                 "                [--slice=64K] [--batch=32] [--workers=4] [--seconds=5]\n"
                 "                [--warmup=1] [--nics=mlx5_0,mlx5_1]\n"
                 "  two nodes:    [--role=initiator|target] --name=N --metadata=host:port\n"
                 "                [--peer=TARGET_NAME] [--listen_host=MY_IP]\n");
    return 2;
  }

  // ---- setup ---------------------------------------------------------------
  // Each request in a batch gets its own block-sized region, so requests in
  // flight never overlap.
  const size_t buf_size = o.block * o.batch;
  MemBuffer src(o.src_mem, buf_size, 0xA5);
  MemBuffer dst(o.dst_mem, buf_size, 0);
  if (o.transport != "cuda" && o.transport != "rdma" &&
      (o.src_mem != "host" || o.dst_mem != "host")) {
    std::fprintf(stderr, "--src/--dst other than host need --transport=cuda or rdma\n");
    return 2;
  }

  // ---- baseline: raw memcpy, no engine --------------------------------------
  // The ceiling for the local path: one thread copying the same bytes a batch
  // moves. Engine overhead = how far "local" falls below this.
  if (o.transport == "memcpy") {
    auto copy_all = [&] { std::memcpy(dst.data(), src.data(), buf_size); };
    const auto warm = Clock::now() + std::chrono::duration<double>(o.warmup);
    while (Clock::now() < warm) copy_all();
    std::vector<double> lat;
    const auto t_start = Clock::now();
    const auto t_end = t_start + std::chrono::duration<double>(o.seconds);
    while (Clock::now() < t_end) {
      const auto t0 = Clock::now();
      copy_all();
      lat.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    }
    const double secs = std::chrono::duration<double>(Clock::now() - t_start).count();
    std::sort(lat.begin(), lat.end());
    std::printf("transport=memcpy block=%s batch=%zu (baseline, 1 thread)\n",
                HumanSize(o.block).c_str(), o.batch);
    std::printf("  throughput: %.2f GB/s   copies: %zu\n",
                static_cast<double>(lat.size()) * static_cast<double>(buf_size) / secs / 1e9,
                lat.size());
    std::printf("  copy latency us: p50 %.1f   p99 %.1f\n", Percentile(lat, 50),
                Percentile(lat, 99));
    return 0;
  }

  std::unique_ptr<metadata::MetadataStore> store = MakeStore(o);
  EngineConfig cfg;
  cfg.slice_size = o.slice;

  // ---- target role: register dst, publish where it is, serve until Ctrl-C --
  // The NIC does all the work; this process only has to stay alive.
  if (o.role == "target") {
    sigset_t sigs;  // block BEFORE threads start, so they inherit the mask
    sigemptyset(&sigs);
    sigaddset(&sigs, SIGINT);
    sigaddset(&sigs, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &sigs, nullptr);

    TransferEngine target(o.name, store.get(), cfg);
    Check(target.InstallTransport(MakeTransport(o)), "install target transport");
    Check(target.RegisterLocalMemory(dst.data(), dst.size(), dst.location()), "register dst");
    Check(store->Put(BenchKey(o.name), std::to_string(reinterpret_cast<uint64_t>(dst.data())) +
                                           " " + std::to_string(dst.size())),
          "publish bench buffer");
    std::printf("target '%s' ready: %s %s on %s. Ctrl-C to stop.\n", o.name.c_str(),
                HumanSize(dst.size()).c_str(), o.dst_mem.c_str(), o.transport.c_str());
    std::fflush(stdout);
    int sig = 0;
    sigwait(&sigs, &sig);
    store->Remove(BenchKey(o.name));
    std::printf("target: last byte = 0x%02X (0xA5 = an initiator WRITE landed)\n", dst.Last());
    return 0;
  }

  // ---- initiator (and local mode: both ends in this process) ---------------
  const std::string self = o.role == "initiator" ? o.name : "bench-initiator";
  const std::string peer = o.role == "initiator" ? o.peer : "bench-target";
  TransferEngine initiator(self, store.get(), cfg);
  std::unique_ptr<TransferEngine> target;  // local mode only

  Check(initiator.InstallTransport(MakeTransport(o)), "install initiator transport");
  Check(initiator.RegisterLocalMemory(src.data(), src.size(), src.location()), "register src");

  uint64_t dst_addr = reinterpret_cast<uint64_t>(dst.data());
  if (o.role == "local") {
    target = std::make_unique<TransferEngine>(peer, store.get(), cfg);
    if (o.transport == "tcp" || o.transport == "rdma") {
      // The target must run a server (TCP) / own QPs and rkeys (RDMA).
      Check(target->InstallTransport(MakeTransport(o)), "install target transport");
    }
    Check(target->RegisterLocalMemory(dst.data(), dst.size(), dst.location()), "register dst");
  } else {
    std::string v;
    Check(store->Get(BenchKey(peer), &v), "find target buffer (is the target running?)");
    size_t peer_size = 0;
    if (std::sscanf(v.c_str(), "%lu %zu", &dst_addr, &peer_size) != 2 || peer_size < buf_size) {
      std::fprintf(stderr, "target buffer too small: start it with the same --block/--batch\n");
      return 2;
    }
  }
  SegmentID target_id;
  Check(initiator.OpenSegment(peer, &target_id), "open segment");

  const OpCode opcode = (o.op == "write") ? OpCode::kWrite : OpCode::kRead;
  std::vector<TransferRequest> requests(o.batch);
  for (size_t i = 0; i < o.batch; ++i) {
    requests[i].opcode = opcode;
    requests[i].source = src.data() + i * o.block;
    requests[i].target_id = target_id;
    requests[i].target_offset = dst_addr + i * o.block;
    requests[i].length = o.block;
  }

  // ---- one batch: allocate, submit, wait, free -----------------------------
  // Returns false if any task failed.
  auto run_batch = [&]() -> bool {
    BatchID b;
    Check(initiator.AllocateBatchID(o.batch, &b), "allocate batch");
    Check(initiator.SubmitTransfer(b, requests), "submit");
    TransferStatus st;
    do {
      Check(initiator.GetBatchTransferStatus(b, &st), "status");
      // yield, not sleep: sleeping would add OS timer latency to every batch.
    } while (st.state == TransferState::kWaiting && (std::this_thread::yield(), true));
    Check(initiator.FreeBatchID(b), "free batch");
    return st.state == TransferState::kCompleted;
  };

  // ---- warmup: connections opened, caches and page tables hot --------------
  const auto warm_end = Clock::now() + std::chrono::duration<double>(o.warmup);
  while (Clock::now() < warm_end) {
    if (!run_batch()) {
      std::fprintf(stderr, "a transfer failed during warmup\n");
      return 1;
    }
  }

  // ---- measured run --------------------------------------------------------
  std::vector<double> latencies_us;
  size_t failed = 0;
  const auto start = Clock::now();
  const auto end = start + std::chrono::duration<double>(o.seconds);
  while (Clock::now() < end) {
    const auto t0 = Clock::now();
    const bool ok = run_batch();
    const auto t1 = Clock::now();
    if (!ok) {
      ++failed;
      continue;  // failed batches don't count as moved bytes
    }
    latencies_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();

  // ---- report --------------------------------------------------------------
  std::sort(latencies_us.begin(), latencies_us.end());
  const double bytes = static_cast<double>(latencies_us.size()) * static_cast<double>(buf_size);
  const double gbps = bytes / elapsed / 1e9;

  std::printf("transport=%s op=%s src=%s dst=%s block=%s batch=%zu workers=%zu\n",
              o.transport.c_str(), o.op.c_str(), o.src_mem.c_str(), o.dst_mem.c_str(),
              HumanSize(o.block).c_str(), o.batch, o.workers);
  std::printf("  throughput: %.2f GB/s   batches: %zu   failed: %zu\n", gbps,
              latencies_us.size(), failed);
  std::printf("  batch latency us: p50 %.1f   p99 %.1f   max %.1f\n",
              Percentile(latencies_us, 50), Percentile(latencies_us, 99),
              latencies_us.empty() ? 0.0 : latencies_us.back());

  // Sanity: a WRITE must have actually landed (the target checks its own
  // copy in two-process mode).
  if (o.role == "local" && opcode == OpCode::kWrite && dst.Last() != 0xA5) {
    std::fprintf(stderr, "data check failed: target buffer not written\n");
    return 1;
  }
  return failed == 0 ? 0 : 1;
}
