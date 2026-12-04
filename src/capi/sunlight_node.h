#pragma once

// SunLight node: the C API, for engines written in other languages (rusglang).
//
// One daemon per node owns every GPU's KV pool, the page slots in it, the
// host arenas and the SSD tier. Each engine process (one per GPU) connects,
// attaches to its GPU and maps the pool. It then asks the daemon for each
// session's page table and never allocates KV slots itself.
//
// KV layout in the pool: [layer][slot][page], where one page is
// page_tokens x bytes_per_token_layer. For an engine that keeps K and V in
// separate buffers per layer, set num_layers = 2 x model layers: pool layer
// 2l is layer l's K and 2l+1 is its V. Each one is then the paged NHD buffer
// that FlashInfer reads: [slots][page_tokens][kv_heads][head_dim].
//
// Every call returns 0 on success, or a StatusCode value (see common/status.h).
// sl_last_error() is the message of the last failure on this thread.
// One client is called from one thread at a time.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SL_ANY_GPU UINT32_MAX

typedef struct sl_daemon sl_daemon;
typedef struct sl_client sl_client;

const char* sl_last_error(void);

// ---- the daemon (one per node) ---------------------------------------------------

typedef struct sl_daemon_config {
  const char* node;               // shared-memory name; engines connect with it
  uint32_t clients;               // engine processes that will connect (ids 0..clients-1)
  uint32_t gpus;                  // GPUs on the node
  const uint32_t* gpu_arena;      // [gpus]: GPU g's socket (host arena index); NULL = all on arena 0
  const int32_t* arena_numa;      // [arenas]: NUMA node of each arena; NULL = one arena, unbound
  uint32_t arenas;                // number of host arenas (>= 1)
  // KV layout
  uint32_t num_layers;            // pool layers (2 x model layers when K and V are apart)
  uint32_t page_tokens;           // tokens per page (e.g. 16)
  uint64_t bytes_per_token_layer; // one token in one pool layer (kv_heads x head_dim x dtype bytes)
  uint32_t head_layers;           // first layers kept warm longest (0 = none)
  // budgets
  uint64_t hbm_budget;            // KV bytes per GPU (the pool an engine attaches must hold this)
  uint64_t host_budget;           // bytes per host arena
  uint32_t max_inflight;          // copies in flight, whole node (0 = default 8)
  uint32_t max_staleness;         // RL: weight versions a KV may lag behind (0 = strict on-policy)
  const char* disk_path;          // SSD tier directory; NULL or "" = no SSD
  uint64_t disk_bytes;            // SSD capacity (0 = unlimited)
  uint64_t timeout_ms;            // an engine silent this long is dead (0 = default 3000)
  int strict;                     // 1 = refuse to start if memlock / HugePages / binding are wrong
  uint32_t decode_cap;            // turn scheduler: decodes per GPU before it counts as full (0 = default 64);
                                  // lower spreads decodes over more GPUs at low concurrency
} sl_daemon_config;

// Starts serving on its own threads. *warnings (optional, valid until
// sl_daemon_stop) is what the startup checks found; "" if all is well.
int sl_daemon_start(const sl_daemon_config* config, sl_daemon** out, const char** warnings);
// The daemon's counters (copies, drops, where resumes' KV came from, ...) as a
// JSON object, written to buf (room for n bytes, NUL included). Returns the
// length it needs: call again with a bigger buf if that is >= n.
uint64_t sl_daemon_stats(sl_daemon* d, char* buf, uint64_t n);
void sl_daemon_stop(sl_daemon* d);

// ---- an engine process -------------------------------------------------------------

int sl_connect(const char* node, uint32_t id, uint64_t timeout_ms, sl_client** out);
void sl_disconnect(sl_client* c);

// Join `gpu` (make it current first) and map the daemon's pool there. `slots`
// pages per pool layer; *pool is the device address of the whole pool.
int sl_attach(sl_client* c, uint32_t gpu, uint32_t slots, void** pool);
// The GPU's interprocess "layer ready" events. Open each one once; *ev is a
// cudaEvent_t (the same object as a driver CUevent).
int sl_ready_events(sl_client* c, uint32_t gpu, uint32_t* count);
int sl_ready_event(sl_client* c, uint32_t gpu, uint32_t i, void** ev);
// A write fence for sl_pause / sl_handoff: an interprocess event. Record it on
// the compute stream right after the session's last KV write.
int sl_fence_create(void** ev);

// ---- sessions ----------------------------------------------------------------------

// prefix (optional): the blocks of a shared prefix, oldest first (from a group prompt).
int sl_open(sl_client* c, uint64_t id, uint64_t tokens, const uint64_t* prefix, uint32_t prefix_len, uint32_t gpu);
int sl_append(sl_client* c, uint64_t id, uint64_t tokens);
int sl_record_tokens(sl_client* c, uint64_t id, const int32_t* ids, uint32_t n);
int sl_seal(sl_client* c, uint64_t id);
// GRPO: one prompt shared by `n` member sessions.
int sl_open_group(sl_client* c, uint64_t prompt, uint64_t prompt_tokens, const uint64_t* members, uint32_t n,
                  uint32_t gpu);
// A tool call starts: park it. fence: from sl_fence_create, recorded after the last KV write (or NULL).
int sl_pause(sl_client* c, uint64_t id, void* fence);
// The tool returned `new_tokens` tokens. gpu = SL_ANY_GPU lets the daemon place
// the turn; *placed (optional) says where it went. kBusy = still restoring:
// wait for its kLayerReady notes.
int sl_resume(sl_client* c, uint64_t id, uint32_t gpu, uint64_t new_tokens, uint32_t* placed);
// Prefill done on this GPU: move it to a decode GPU; *gpu says which.
int sl_handoff(sl_client* c, uint64_t id, void* fence, uint32_t* gpu);
// spans (optional, room for *n_spans; *n_spans is set to the number written): weight version per token range.
typedef struct sl_span {
  uint64_t first_token;
  uint64_t version;
} sl_span;
int sl_finish(sl_client* c, uint64_t id, sl_span* spans, uint32_t* n_spans);

// The session's page table on its GPU, prefix first: page i of its KV is at
// slot table[i] in every pool layer. *n: room in, entries out. Ask again
// after open / append / resume.
int sl_slots(sl_client* c, uint64_t id, uint32_t* table, uint32_t* n);

typedef struct sl_info {
  uint8_t state;  // 0 active, 1 parked, 2 restoring, 3 finished, 4 stale
  uint32_t gpu;
  uint8_t needs_recompute;
} sl_info;
int sl_query(sl_client* c, uint64_t id, sl_info* info);
// Where a turn should run (the daemon's turn scheduler; changes nothing): of
// session `id` (0 = a new one) bringing `new_tokens` new tokens. *gpu: the GPU;
// *cold = 1 if it is a prefill (a new session, a long observation), 0 if a
// decode. For an engine that routes turns between its GPUs itself.
int sl_place(sl_client* c, uint64_t id, uint64_t new_tokens, uint32_t* gpu, int32_t* cold);

// ---- RL ----------------------------------------------------------------------------

// An in-place weight upload finished on `gpu` (SL_ANY_GPU = every GPU).
// stale (optional, room for *n_stale; *n_stale is set to the number written): sessions that went stale.
int sl_set_weight_version(sl_client* c, uint64_t version, uint32_t gpu, uint64_t* stale, uint32_t* n_stale);
// A stale session: KV from *from_token on must be recomputed (prefill it again).
int sl_recompute(sl_client* c, uint64_t id, uint32_t gpu, uint64_t* from_token);

// ---- notes from the daemon (read them every scheduler step) ------------------------

#define SL_NOTE_LAYER_READY 0  // layer `layer` of `block` landed: wait on ready event `event`
#define SL_NOTE_STALE 1        // trajectory `block` went stale: take it out of the batch, then sl_recompute
typedef struct sl_note {
  uint32_t kind;
  uint32_t gpu;
  uint32_t layer;
  uint32_t event;
  uint64_t block;
} sl_note;
// 1 = *note filled, 0 = none waiting.
int sl_next_note(sl_client* c, sl_note* note);

#ifdef __cplusplus
}
#endif