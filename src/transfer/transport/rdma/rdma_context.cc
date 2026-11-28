#include "transfer/transport/rdma/rdma_context.h"

#include <algorithm>
#include <cstring>

namespace sunlight::transfer {

namespace {

bool IsZero(const ibv_gid& g) {
  return std::all_of(std::begin(g.raw), std::end(g.raw), [](uint8_t b) { return b == 0; });
}

// ::ffff:a.b.c.d -- the GID Soft-RoCE / RoCEv2 derives from an IPv4 address.
bool IsIpv4Mapped(const ibv_gid& g) {
  return std::all_of(g.raw, g.raw + 10, [](uint8_t b) { return b == 0; }) &&
         g.raw[10] == 0xff && g.raw[11] == 0xff;
}

// Each port has a GID table (one entry per IP address / RoCE version).
// Prefer IPv4-mapped (routable RoCEv2), else the first non-empty entry.
int PickGid(ibv_context* ctx, uint8_t port, int table_len) {
  int first = -1;
  for (int i = 0; i < table_len; ++i) {
    ibv_gid g{};
    if (ibv_query_gid(ctx, port, i, &g) != 0 || IsZero(g)) continue;
    if (IsIpv4Mapped(g)) return i;
    if (first < 0) first = i;
  }
  return first;
}

}  // namespace

Status RdmaContext::Open(const std::string& device, const Options& opt,
                         std::unique_ptr<RdmaContext>* out) {
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  if (list == nullptr) return Status::TransportError("ibv_get_device_list failed: no RDMA support");
  ibv_device* dev = nullptr;
  for (int i = 0; i < n; ++i) {
    if (device == ibv_get_device_name(list[i])) dev = list[i];
  }
  if (dev == nullptr) {
    ibv_free_device_list(list);
    return Status::NotFound("RDMA device not found: " + device);
  }

  // From here on, an early return lets ~RdmaContext free whatever was made.
  std::unique_ptr<RdmaContext> c(new RdmaContext());
  c->name_ = device;
  c->ctx_ = ibv_open_device(dev);
  ibv_free_device_list(list);  // the opened context doesn't need the list
  if (c->ctx_ == nullptr) return Status::TransportError("ibv_open_device failed: " + device);

  ibv_device_attr dattr{};
  ibv_port_attr pattr{};
  if (ibv_query_device(c->ctx_, &dattr) != 0 || ibv_query_port(c->ctx_, c->port_, &pattr) != 0) {
    return Status::TransportError("ibv_query_device/port failed: " + device);
  }
  if (pattr.state != IBV_PORT_ACTIVE) {
    return Status::TransportError(device + ": port is not active (link down?)");
  }
  c->lid_ = pattr.lid;
  c->mtu_ = pattr.active_mtu;
  c->max_wr_ = std::min(opt.max_wr, dattr.max_qp_wr);
  c->max_rd_atomic_ = static_cast<uint8_t>(std::clamp(dattr.max_qp_rd_atom, 1, 16));

  c->gid_index_ = opt.gid_index >= 0 ? opt.gid_index : PickGid(c->ctx_, c->port_, pattr.gid_tbl_len);
  if (c->gid_index_ < 0 || ibv_query_gid(c->ctx_, c->port_, c->gid_index_, &c->gid_) != 0 ||
      IsZero(c->gid_)) {
    return Status::TransportError(device + ": no usable GID (does the netdev have an IP?)");
  }

  c->pd_ = ibv_alloc_pd(c->ctx_);
  if (c->pd_ == nullptr) return Status::TransportError("ibv_alloc_pd failed: " + device);
  c->cq_ = ibv_create_cq(c->ctx_, std::min(opt.cq_entries, dattr.max_cqe), nullptr, nullptr, 0);
  if (c->cq_ == nullptr) return Status::TransportError("ibv_create_cq failed: " + device);

  *out = std::move(c);
  return Status::OK();
}

RdmaContext::~RdmaContext() {
  // Reverse order of creation. QPs and MRs must already be gone (owner's job).
  if (cq_ != nullptr) ibv_destroy_cq(cq_);
  if (pd_ != nullptr) ibv_dealloc_pd(pd_);
  if (ctx_ != nullptr) ibv_close_device(ctx_);
}

Status RdmaContext::RegisterMemory(void* addr, size_t len, bool remote, ibv_mr** out) const {
  int access = IBV_ACCESS_LOCAL_WRITE;  // the NIC may write here (RDMA READ lands locally)
  if (remote) access |= IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
  // Pins the pages and gives the NIC the virtual->physical mapping.
  ibv_mr* mr = ibv_reg_mr(pd_, addr, len, access);
  if (mr == nullptr) {
    return Status::TransportError("ibv_reg_mr failed on " + name_ + ": " + std::strerror(errno));
  }
  *out = mr;
  return Status::OK();
}

Status RdmaContext::CreateQp(ibv_qp** out) const {
  ibv_qp_init_attr init{};
  init.send_cq = cq_;
  init.recv_cq = cq_;
  init.qp_type = IBV_QPT_RC;  // reliable connected: the NIC retransmits, in order
  init.cap.max_send_wr = static_cast<uint32_t>(max_wr_);
  init.cap.max_recv_wr = 1;  // one-sided READ/WRITE never consume receives
  init.cap.max_send_sge = 1;
  init.cap.max_recv_sge = 1;
  ibv_qp* qp = ibv_create_qp(pd_, &init);
  if (qp == nullptr) return Status::TransportError("ibv_create_qp failed on " + name_);

  ibv_qp_attr a{};
  a.qp_state = IBV_QPS_INIT;
  a.pkey_index = 0;
  a.port_num = port_;
  a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
  if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) !=
      0) {
    ibv_destroy_qp(qp);
    return Status::TransportError("QP -> INIT failed on " + name_);
  }
  *out = qp;
  return Status::OK();
}

QpInfo RdmaContext::Describe(const ibv_qp* qp, uint32_t psn) const {
  QpInfo info;
  std::memcpy(info.gid, gid_.raw, sizeof(info.gid));
  info.lid = lid_;
  info.qpn = qp->qp_num;
  info.psn = psn;
  return info;
}

Status RdmaContext::Connect(ibv_qp* qp, const QpInfo& remote, uint32_t local_psn) const {
  // RTR: learn who the other end is (address, QP number, first PSN).
  ibv_qp_attr a{};
  a.qp_state = IBV_QPS_RTR;
  a.path_mtu = mtu_;
  a.dest_qp_num = remote.qpn;
  a.rq_psn = remote.psn;
  a.max_dest_rd_atomic = max_rd_atomic_;
  a.min_rnr_timer = 12;
  a.ah_attr.is_global = 1;  // RoCE always routes by GID (it's an IP network)
  std::memcpy(a.ah_attr.grh.dgid.raw, remote.gid, sizeof(remote.gid));
  a.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_index_);
  a.ah_attr.grh.hop_limit = 64;
  a.ah_attr.dlid = remote.lid;
  a.ah_attr.port_num = port_;
  if (ibv_modify_qp(qp, &a,
                    IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                        IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
    return Status::TransportError("QP -> RTR failed on " + name_);
  }

  // RTS: timeouts and retries for our own sends.
  a = ibv_qp_attr{};
  a.qp_state = IBV_QPS_RTS;
  a.timeout = 14;    // 4.096us * 2^14 ~= 67 ms per attempt
  a.retry_cnt = 7;   // then the WR fails with a retry-exceeded error
  a.rnr_retry = 7;   // 7 = retry forever on "receiver not ready"
  a.sq_psn = local_psn;
  a.max_rd_atomic = max_rd_atomic_;
  if (ibv_modify_qp(qp, &a,
                    IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                        IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
    return Status::TransportError("QP -> RTS failed on " + name_);
  }
  return Status::OK();
}

}  
