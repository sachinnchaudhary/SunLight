#include "capi/sunlight_node.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "trajectory/device/cuda_ipc_kv.h"
#include "trajectory/node/client.h"
#include "trajectory/node/daemon.h"

using namespace sunlight;
using namespace sunlight::trajectory;
using namespace sunlight::trajectory::node;

struct sl_daemon {
  std::unique_ptr<NodeDaemon> d;
};
struct sl_client {
  std::unique_ptr<NodeClient> c;
};

namespace {
thread_local std::string g_error;
constexpr uint32_t kReadyEvents = 64;

int Ret(const Status& s) {
  if (s.ok()) return 0;
  g_error = s.message();
  return static_cast<int>(s.code());
}
int Cuda(const char* what, cudaError_t e) {
  if (e == cudaSuccess) return 0;
  return Ret(Status::TransportError(std::string(what) + ": " + cudaGetErrorString(e)));
}
std::vector<uint8_t> FenceHandle(void* fence, Status* s) {
  std::vector<uint8_t> h;
  if (fence != nullptr) *s = ExportFence(static_cast<cudaEvent_t>(fence), &h);
  return h;
}
}  // namespace

extern "C" {

const char* sl_last_error(void) { return g_error.c_str(); }

int sl_daemon_start(const sl_daemon_config* cfg, sl_daemon** out, const char** warnings) {
  DaemonConfig c;
  c.node = cfg->node;
  c.clients = cfg->clients;
  c.strict = cfg->strict != 0;
  if (cfg->decode_cap != 0) c.scheduler.decode_cap = cfg->decode_cap;
  if (cfg->timeout_ms != 0) c.timeout_ms = cfg->timeout_ms;
  c.policy.layout = KvLayout{cfg->num_layers, cfg->page_tokens, cfg->bytes_per_token_layer, cfg->head_layers};
  c.policy.hbm_budget = cfg->hbm_budget;
  c.policy.host_budget = cfg->host_budget;
  if (cfg->max_inflight != 0) c.policy.max_inflight = cfg->max_inflight;
  c.policy.max_staleness = cfg->max_staleness;
  c.policy.gpu_arena.assign(cfg->gpus, 0);
  if (cfg->gpu_arena != nullptr) c.policy.gpu_arena.assign(cfg->gpu_arena, cfg->gpu_arena + cfg->gpus);
  const uint32_t arenas = cfg->arenas == 0 ? 1 : cfg->arenas;
  c.arena_numa.assign(arenas, -1);
  if (cfg->arena_numa != nullptr) c.arena_numa.assign(cfg->arena_numa, cfg->arena_numa + arenas);
  if (cfg->disk_path != nullptr) c.disk.path = cfg->disk_path;
  c.disk.capacity_bytes = cfg->disk_bytes;

  const KvLayout layout = c.policy.layout;
  GpuFactory make = [layout](uint32_t g, const std::vector<HostTier*>& hosts, std::unique_ptr<PooledKv>* kv) {
    std::unique_ptr<CudaIpcKv> dev;
    Status s = CudaIpcKv::Create(static_cast<int>(g), layout, hosts, kReadyEvents, &dev);
    if (s.ok()) *kv = std::move(dev);
    return s;
  };
  auto d = std::make_unique<sl_daemon>();
  if (int r = Ret(NodeDaemon::Create(std::move(c), make, &d->d))) return r;
  if (warnings != nullptr) *warnings = d->d->warnings().c_str();
  *out = d.release();
  return 0;
}

void sl_daemon_stop(sl_daemon* d) { delete d; }

uint64_t sl_daemon_stats(sl_daemon* d, char* buf, uint64_t n) {
  const std::string s = d->d->StatsJson();
  if (buf != nullptr && n > 0) {
    const uint64_t k = std::min<uint64_t>(s.size(), n - 1);
    std::memcpy(buf, s.data(), k);
    buf[k] = '\0';
  }
  return s.size();
}

int sl_connect(const char* node, uint32_t id, uint64_t timeout_ms, sl_client** out) {
  auto c = std::make_unique<sl_client>();
  if (int r = Ret(NodeClient::Connect(node, id, &c->c, timeout_ms == 0 ? 3000 : timeout_ms))) return r;
  *out = c.release();
  return 0;
}

void sl_disconnect(sl_client* c) { delete c; }

int sl_attach(sl_client* c, uint32_t gpu, uint32_t slots, void** pool) {
  std::vector<uint8_t> h;
  if (int r = Ret(c->c->Attach(gpu, slots, &h))) return r;
  return Ret(OpenKvPool(h, pool));
}

int sl_ready_events(sl_client* /*c*/, uint32_t /*gpu*/, uint32_t* count) {
  *count = kReadyEvents;
  return 0;
}

int sl_ready_event(sl_client* c, uint32_t gpu, uint32_t i, void** ev) {
  std::vector<uint8_t> h;
  if (int r = Ret(c->c->EventHandle(gpu, i, &h))) return r;
  cudaEvent_t e = nullptr;
  if (int r = Ret(OpenReadyEvent(h, &e))) return r;
  *ev = e;
  return 0;
}

int sl_fence_create(void** ev) {
  cudaEvent_t e = nullptr;
  if (int r = Cuda("cudaEventCreate", cudaEventCreateWithFlags(&e, cudaEventInterprocess | cudaEventDisableTiming))) {
    return r;
  }
  *ev = e;
  return 0;
}

int sl_open(sl_client* c, uint64_t id, uint64_t tokens, const uint64_t* prefix, uint32_t prefix_len, uint32_t gpu) {
  std::vector<BlockId> p;
  if (prefix != nullptr) p.assign(prefix, prefix + prefix_len);
  return Ret(c->c->Open(id, tokens, p, gpu));
}

int sl_append(sl_client* c, uint64_t id, uint64_t tokens) { return Ret(c->c->Append(id, tokens)); }

int sl_record_tokens(sl_client* c, uint64_t id, const int32_t* ids, uint32_t n) {
  return Ret(c->c->RecordTokens(id, std::vector<int32_t>(ids, ids + n)));
}

int sl_seal(sl_client* c, uint64_t id) { return Ret(c->c->Seal(id)); }

int sl_open_group(sl_client* c, uint64_t prompt, uint64_t prompt_tokens, const uint64_t* members, uint32_t n,
                  uint32_t gpu) {
  return Ret(c->c->OpenGroup(prompt, prompt_tokens, std::vector<TrajId>(members, members + n), gpu));
}

int sl_pause(sl_client* c, uint64_t id, void* fence) {
  Status s;
  const std::vector<uint8_t> h = FenceHandle(fence, &s);
  if (int r = Ret(s)) return r;
  return Ret(c->c->Pause(id, fence != nullptr ? &h : nullptr));
}

int sl_resume(sl_client* c, uint64_t id, uint32_t gpu, uint64_t new_tokens, uint32_t* placed) {
  Status s = c->c->Resume(id, gpu, new_tokens);
  if (placed != nullptr && (s.ok() || s.code() == StatusCode::kBusy)) {
    NodeClient::Info info;
    if (c->c->Query(id, &info).ok()) *placed = info.gpu;
  }
  return Ret(s);
}

int sl_handoff(sl_client* c, uint64_t id, void* fence, uint32_t* gpu) {
  Status s;
  const std::vector<uint8_t> h = FenceHandle(fence, &s);
  if (int r = Ret(s)) return r;
  return Ret(c->c->Handoff(id, fence != nullptr ? &h : nullptr, gpu));
}

int sl_finish(sl_client* c, uint64_t id, sl_span* spans, uint32_t* n_spans) {
  std::vector<VersionSpan> v;
  if (int r = Ret(c->c->Finish(id, &v))) return r;
  if (spans != nullptr && n_spans != nullptr) {
    const uint32_t n = std::min<uint32_t>(*n_spans, static_cast<uint32_t>(v.size()));
    for (uint32_t i = 0; i < n; ++i) spans[i] = sl_span{v[i].first_token, v[i].version};
    *n_spans = n;
  }
  return 0;
}

int sl_slots(sl_client* c, uint64_t id, uint32_t* table, uint32_t* n) {
  std::vector<uint32_t> t;
  if (int r = Ret(c->c->Slots(id, &t))) return r;
  if (t.size() > *n) {
    *n = static_cast<uint32_t>(t.size());  // tells the caller how much room it needs
    return Ret(Status::ResourceExhausted("page table larger than the buffer"));
  }
  std::copy(t.begin(), t.end(), table);
  *n = static_cast<uint32_t>(t.size());
  return 0;
}

int sl_query(sl_client* c, uint64_t id, sl_info* info) {
  NodeClient::Info i;
  if (int r = Ret(c->c->Query(id, &i))) return r;
  info->state = static_cast<uint8_t>(i.state);
  info->gpu = i.gpu;
  info->needs_recompute = i.needs_recompute ? 1 : 0;
  return 0;
}

int sl_set_weight_version(sl_client* c, uint64_t version, uint32_t gpu, uint64_t* stale, uint32_t* n_stale) {
  std::vector<TrajId> v;
  if (int r = Ret(c->c->SetWeightVersion(version, &v, gpu))) return r;
  if (stale != nullptr && n_stale != nullptr) {
    const uint32_t n = std::min<uint32_t>(*n_stale, static_cast<uint32_t>(v.size()));
    std::copy(v.begin(), v.begin() + n, stale);
    *n_stale = n;
  }
  return 0;
}

int sl_recompute(sl_client* c, uint64_t id, uint32_t gpu, uint64_t* from_token) {
  return Ret(c->c->Recompute(id, from_token, gpu));
}

int sl_place(sl_client* c, uint64_t id, uint64_t new_tokens, uint32_t* gpu, int32_t* cold) {
  bool is_cold = false;
  const int r = Ret(c->c->Place(id, new_tokens, gpu, &is_cold));
  if (cold != nullptr) *cold = is_cold ? 1 : 0;
  return r;
}

int sl_next_note(sl_client* c, sl_note* note) {
  Note n;
  if (!c->c->NextNote(&n)) return 0;
  *note = sl_note{n.kind, n.gpu, n.layer, n.event, n.block};
  return 1;
}

}  // extern "C"