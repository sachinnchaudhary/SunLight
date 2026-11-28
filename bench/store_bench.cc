// store_bench: Put/Get throughput and latency of the Store.
//
// One process (Master + storage nodes + benchmark client, data over TCP):
//   store_bench --value=1M --batch=8 --threads=4 --nodes=2 --seconds=5
//
// Across processes / machines:
//   host0$ store_bench --role=master --port=50051 --meta_port=8080
//   hostN$ store_bench --role=storage --name=s1 --master=<host0>:50051   (continues)
//              --metadata=<host0>:8080 --segment=4G --listen_host=<hostN ip> [--transport=rdma]
//   hostC$ store_bench --role=client --master=<host0>:50051 --metadata=<host0>:8080   (continues)
//              --listen_host=<hostC ip> --value=4M --batch=16 [--transport=rdma]
//
// Phase 1 Puts fresh keys (up to ~70% of capacity), phase 2 Gets them back at
// random, then everything is removed. Batch latency is reported per phase.

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "metadata/http_metadata_store.h"
#include "metadata/metadata_server.h"
#include "metadata/metadata_store.h"
#include "store/client/store_client.h"
#include "store/master/master_client.h"
#include "store/master/master_server.h"
#include "store/master/master_service.h"

using namespace sunlight;
using namespace sunlight::store;
using SteadyClock = std::chrono::steady_clock;

namespace {

struct Options {
  std::string role = "all";  // all | master | storage | client
  std::string master, metadata, name = "s1", transport = "tcp", listen_host = "127.0.0.1";
  int port = 50051, meta_port = 8080;
  size_t value = 1 << 20, batch = 8, threads = 4, nodes = 2, replicas = 1;
  size_t segment = 256u << 20;
  double seconds = 5;
  bool zero_copy = true;
  // SSD tier (S10), --role=all: every node gets <disk_path>/node<i>; after the
  // Put phase everything is moved to SSD and RAM freed, so Gets hit disk.
  std::string disk_path, disk_backend = "bucket";
  size_t disk_capacity = 0;
  uint64_t lease_ms = 10'000;
};

bool ParseSize(const std::string& s, size_t* out) {
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (end == s.c_str() || v == 0) return false;
  size_t mult = 1;
  if (*end == 'K' || *end == 'k') mult = 1ull << 10, ++end;
  else if (*end == 'M' || *end == 'm') mult = 1ull << 20, ++end;
  else if (*end == 'G' || *end == 'g') mult = 1ull << 30, ++end;
  if (*end != '\0') return false;
  *out = static_cast<size_t>(v) * mult;
  return true;
}

bool Parse(int argc, char** argv, Options* o) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const size_t eq = a.find('=');
    if (a.rfind("--", 0) != 0 || eq == std::string::npos) return false;
    const std::string k = a.substr(2, eq - 2), v = a.substr(eq + 1);
    bool ok = true;
    if (k == "role") o->role = v;
    else if (k == "master") o->master = v;
    else if (k == "metadata") o->metadata = v;
    else if (k == "name") o->name = v;
    else if (k == "transport") o->transport = v;
    else if (k == "listen_host") o->listen_host = v;
    else if (k == "port") o->port = std::atoi(v.c_str());
    else if (k == "meta_port") o->meta_port = std::atoi(v.c_str());
    else if (k == "value") ok = ParseSize(v, &o->value);
    else if (k == "batch") ok = ParseSize(v, &o->batch);
    else if (k == "threads") ok = ParseSize(v, &o->threads);
    else if (k == "nodes") ok = ParseSize(v, &o->nodes);
    else if (k == "replicas") ok = ParseSize(v, &o->replicas);
    else if (k == "segment") ok = ParseSize(v, &o->segment);
    else if (k == "seconds") o->seconds = std::atof(v.c_str());
    else if (k == "zero_copy") o->zero_copy = v != "0";
    else if (k == "disk_path") o->disk_path = v;
    else if (k == "disk_backend") o->disk_backend = v;
    else if (k == "disk_capacity") ok = ParseSize(v, &o->disk_capacity);
    else ok = false;
    if (!ok) {
      std::fprintf(stderr, "bad option: %s\n", a.c_str());
      return false;
    }
  }
  return true;
}

double Pct(std::vector<double>& v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p / 100 * static_cast<double>(v.size())))];
}

void WaitForSignal() {
  sigset_t s;
  sigemptyset(&s);
  sigaddset(&s, SIGINT);
  sigaddset(&s, SIGTERM);
  int sig = 0;
  sigwait(&s, &sig);
}

void BlockSignals() {  // before any thread starts: only sigwait() gets them
  sigset_t s;
  sigemptyset(&s);
  sigaddset(&s, SIGINT);
  sigaddset(&s, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &s, nullptr);
}

// ---- the benchmark itself ----------------------------------------------------------------

int RunBench(const Options& o, MasterApi* master, metadata::MetadataStore* meta,
             uint64_t capacity, const std::function<void()>& between = nullptr) {
  ClientConfig c;
  c.name = "bench-client";
  c.lease_ttl_ms = o.lease_ms;
  c.transport = o.transport;
  c.listen_host = o.listen_host;
  c.use_local_transport = false;  // measure the network path even in --role=all
  // Staging only needed when not zero-copy: one batch per thread.
  c.local_buffer_size = o.zero_copy ? 0 : o.threads * o.batch * o.value + (1 << 20);
  StoreClient client(c, master, meta);
  if (Status s = client.Init(); !s.ok()) {
    std::fprintf(stderr, "client init: %s\n", s.ToString().c_str());
    return 1;
  }

  // Fill at most ~70% so phase 1 measures Puts, not eviction.
  const size_t per_thread_cap = std::max<size_t>(
      o.batch, static_cast<size_t>(0.7 * static_cast<double>(capacity) /
                                   static_cast<double>(o.value * o.replicas * o.threads)));
  ReplicateConfig rc;
  rc.replica_num = o.replicas;

  struct Result {
    std::vector<double> put_us, get_us;
    size_t puts = 0, gets = 0, put_fail = 0, get_fail = 0, bad_data = 0;
    double put_busy_s = 0;  // time actually spent putting (phase 1 may end early: store ~full)
    std::vector<std::string> keys;
  };
  std::vector<Result> res(o.threads);
  // 0 = put, 1 = stop putting (between-phase hook runs), 2 = get, 3 = done.
  std::atomic<int> phase{0};
  std::atomic<size_t> done_putting{0};

  auto worker = [&](size_t t) {
    Result& r = res[t];
    std::vector<uint8_t> buf(o.batch * o.value);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(i * 7 + t);
    std::vector<uint8_t> in(o.batch * o.value);
    if (o.zero_copy) {
      client.RegisterBuffer(buf.data(), buf.size());
      client.RegisterBuffer(in.data(), in.size());
    }
    std::mt19937_64 rng(t + 1);

    // Phase 1: Put.
    const auto p1 = SteadyClock::now();
    while (phase.load() == 0 && r.keys.size() + o.batch <= per_thread_cap) {
      std::vector<StoreClient::PutItem> items;
      for (size_t b = 0; b < o.batch; ++b) {
        items.push_back({"t" + std::to_string(t) + "_" + std::to_string(r.keys.size() + b),
                         buf.data() + b * o.value, o.value});
      }
      const auto t0 = SteadyClock::now();
      auto st = client.BatchPut(items, rc);
      r.put_us.push_back(std::chrono::duration<double, std::micro>(SteadyClock::now() - t0).count());
      for (size_t b = 0; b < items.size(); ++b) {
        if (st[b].ok()) {
          ++r.puts;
          r.keys.push_back(items[b].key);
        } else {
          ++r.put_fail;
        }
      }
    }
    r.put_busy_s = std::chrono::duration<double>(SteadyClock::now() - p1).count();
    ++done_putting;
    while (phase.load() < 2) std::this_thread::yield();

    // Phase 2: Get random keys we wrote, and check the bytes.
    while (phase.load() == 2 && !r.keys.empty()) {
      std::vector<StoreClient::GetItem> items;
      for (size_t b = 0; b < o.batch; ++b) {
        items.push_back({r.keys[rng() % r.keys.size()], in.data() + b * o.value, o.value});
      }
      const auto t0 = SteadyClock::now();
      auto st = client.BatchGet(&items);
      r.get_us.push_back(std::chrono::duration<double, std::micro>(SteadyClock::now() - t0).count());
      for (size_t b = 0; b < items.size(); ++b) {
        if (!st[b].ok()) {
          ++r.get_fail;
          continue;
        }
        ++r.gets;
        if (in[b * o.value + o.value - 1] != buf[b * o.value + o.value - 1]) ++r.bad_data;
      }
    }
  };

  std::vector<std::thread> ts;
  auto t_start = SteadyClock::now();
  for (size_t t = 0; t < o.threads; ++t) ts.emplace_back(worker, t);
  std::this_thread::sleep_for(std::chrono::duration<double>(o.seconds));
  phase = 1;
  while (done_putting.load() < o.threads) std::this_thread::yield();
  if (between) between();  // e.g. --disk: move everything to SSD before the Gets
  double put_secs = 0;  // the slowest thread bounds the phase
  t_start = SteadyClock::now();
  phase = 2;
  std::this_thread::sleep_for(std::chrono::duration<double>(o.seconds));
  phase = 3;
  for (auto& t : ts) t.join();
  const double get_secs = std::chrono::duration<double>(SteadyClock::now() - t_start).count();

  Result all;
  for (auto& r : res) {
    all.put_us.insert(all.put_us.end(), r.put_us.begin(), r.put_us.end());
    all.get_us.insert(all.get_us.end(), r.get_us.begin(), r.get_us.end());
    all.puts += r.puts;
    put_secs = std::max(put_secs, r.put_busy_s);
    all.gets += r.gets;
    all.put_fail += r.put_fail;
    all.get_fail += r.get_fail;
    all.bad_data += r.bad_data;
    for (auto& k : r.keys) client.Remove(k, /*force=*/true);
  }
  const double v = static_cast<double>(o.value);
  std::printf("store_bench transport=%s value=%zuKiB batch=%zu threads=%zu replicas=%zu zero_copy=%d\n",
              o.transport.c_str(), o.value >> 10, o.batch, o.threads, o.replicas, o.zero_copy);
  std::printf("  put: %8.0f obj/s  %6.2f GB/s  batch p50 %8.0f us  p99 %8.0f us  failed %zu\n",
              static_cast<double>(all.puts) / put_secs,
              static_cast<double>(all.puts) * v * static_cast<double>(o.replicas) / put_secs / 1e9,
              Pct(all.put_us, 50), Pct(all.put_us, 99), all.put_fail);
  std::printf("  get: %8.0f obj/s  %6.2f GB/s  batch p50 %8.0f us  p99 %8.0f us  failed %zu\n",
              static_cast<double>(all.gets) / get_secs,
              static_cast<double>(all.gets) * v / get_secs / 1e9, Pct(all.get_us, 50),
              Pct(all.get_us, 99), all.get_fail);
  if (all.bad_data != 0) {
    std::fprintf(stderr, "DATA MISMATCH in %zu objects\n", all.bad_data);
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  if (!Parse(argc, argv, &o)) {
    std::fprintf(stderr,
                 "usage: store_bench [--role=all|master|storage|client] [--value=1M] [--batch=8]\n"
                 "         [--threads=4] [--replicas=1] [--seconds=5] [--zero_copy=1]\n"
                 "         [--transport=tcp|rdma] [--listen_host=IP]\n"
                 "  all:     [--nodes=2] [--segment=256M]\n"
                 "           [--disk_path=DIR] [--disk_backend=bucket|file_per_key] [--disk_capacity=0]\n"
                 "  master:  [--port=50051] [--meta_port=8080]\n"
                 "  storage: --name=N --master=H:P --metadata=H:P [--segment=256M]\n"
                 "  client:  --master=H:P --metadata=H:P\n");
    return 2;
  }
  BlockSignals();

  if (o.role == "master") {
    metadata::MetadataServer meta;
    if (!meta.Start("0.0.0.0", static_cast<uint16_t>(o.meta_port)).ok()) return 1;
    MasterConfig mc;
    mc.eviction_interval_ms = 1000;
    MasterService master(mc);
    MasterServer server(&master);
    if (!server.Start("0.0.0.0", static_cast<uint16_t>(o.port)).ok()) return 1;
    std::printf("master on :%d, metadata on :%d. Ctrl-C to stop.\n", o.port, o.meta_port);
    std::fflush(stdout);
    WaitForSignal();
    return 0;
  }
  if (o.role == "storage") {
    metadata::HttpMetadataStore meta(o.metadata);
    MasterClient master(o.master);
    ClientConfig c;
    c.name = o.name;
    c.transport = o.transport;
    c.listen_host = o.listen_host;
    c.global_segment_size = o.segment;
    StoreClient node(c, &master, &meta);
    if (Status s = node.Init(); !s.ok()) {
      std::fprintf(stderr, "storage init: %s\n", s.ToString().c_str());
      return 1;
    }
    std::printf("storage node %s: %zu MiB donated. Ctrl-C to stop.\n", o.name.c_str(),
                o.segment >> 20);
    std::fflush(stdout);
    WaitForSignal();
    return 0;
  }
  if (o.role == "client") {
    metadata::HttpMetadataStore meta(o.metadata);
    MasterClient master(o.master);
    MasterService::Stats st;
    if (Status s = master.GetStats(&st); !s.ok() || st.capacity == 0) {
      std::fprintf(stderr, "no storage mounted on the master (%s)\n", s.ToString().c_str());
      return 1;
    }
    return RunBench(o, &master, &meta, st.capacity);
  }

  // role=all: everything in this process; client <-> nodes still go over the network.
  const bool disk = !o.disk_path.empty();
  if (disk) o.lease_ms = 200;  // so RAM can be freed right after offload
  metadata::InMemoryMetadataStore meta;
  MasterConfig mc;
  if (disk) {
    mc.lease_ttl_ms = o.lease_ms;
    mc.offload_mode = "on_evict";
    mc.eviction_high_watermark = 2.0;  // never on its own: the bench decides when
    mc.eviction_ratio = 1.0;           // a forced pass frees all it can
  }
  MasterService master(mc);
  std::vector<std::unique_ptr<StoreClient>> nodes;
  for (size_t i = 0; i < o.nodes; ++i) {
    ClientConfig c;
    c.name = "node" + std::to_string(i);
    c.transport = o.transport;
    c.listen_host = o.listen_host;
    c.use_local_transport = false;
    c.global_segment_size = o.segment;
    if (disk) {
      c.disk.disk.path = o.disk_path + "/node" + std::to_string(i);
      c.disk.disk.backend = o.disk_backend;
      c.disk.disk.capacity_bytes = o.disk_capacity;
      c.disk.heartbeat_interval_ms = 5;
      c.disk.batch = 256;
      c.disk.serve_buffer_size = std::max<size_t>(64u << 20, 2 * o.threads * o.batch * o.value);
    }
    nodes.push_back(std::make_unique<StoreClient>(c, &master, &meta));
    if (Status s = nodes.back()->Init(); !s.ok()) {
      std::fprintf(stderr, "node init: %s\n", s.ToString().c_str());
      return 1;
    }
  }
  std::function<void()> to_ssd;
  if (disk) {
    to_ssd = [&] {
      const size_t objects = master.GetStats().objects;
      const auto t0 = SteadyClock::now();
      master.EvictOnce(/*force=*/true);  // memory "pressure": queue everything for SSD
      const auto deadline = t0 + std::chrono::seconds(300);
      while (master.GetStats().on_disk < objects && SteadyClock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      const double secs = std::chrono::duration<double>(SteadyClock::now() - t0).count();
      const size_t on_disk = master.GetStats().on_disk;
      std::printf("  offload: %zu/%zu objects RAM -> SSD in %.2f s = %.2f GB/s\n", on_disk,
                  objects, secs, static_cast<double>(on_disk * o.value) / secs / 1e9);
      std::this_thread::sleep_for(std::chrono::milliseconds(o.lease_ms + 50));
      master.EvictOnce(/*force=*/true);  // free the RAM copies: Gets must use the SSD
      std::printf("  RAM in use after eviction: %llu MiB (Gets below read from SSD)\n",
                  static_cast<unsigned long long>(master.GetStats().used >> 20));
      std::fflush(stdout);
    };
  }
  return RunBench(o, &master, &meta, master.GetStats().capacity, to_ssd);
}
