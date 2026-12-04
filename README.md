Sunlight provides infra behind trajectory and replication of some parts of MoonCake which includes Transfer-Engine and Store-Engine.
Main focus of this repo is to build infra behind trajectory and getting good understanding of huge MoonCake repo by replicating some pieces of it.

SunLight provides robust foundation and working infra for Trajectory-Engine which tested on Lotus a internal RL infra i created. For transfer-engine RDMA part is yet to test due to not having Multi node compute clusture. Store-engine though works nicely with lot of optimization i am going to make over the time.

**SunLight blog:** https://sachinnchaudhary.github.io/SunLight.html

**Sunlight has three main pieces:**

## Trajectory-Engine:

trajectory are becoming longer with high latency tool calls. this needs infra for single unit as trajectory. this is what Trajectory-Engine does. Trajectory-Engine integrates nicely with RL and multi gpu PD disaggregation.

### Benchmarks of trajectory-engine:

*Measured on Lotus (RL loop) with rusglang + SunLight, 32 episodes per run. Setup contained 3x H100 80GB, one rusglang engine per GPU. tested on Qwen3-4B-Instruct-2507 model.*

| metric                                  | rusglang     | + SunLight (run 1 / run 2)   |
|-----------------------------------------|--------------|------------------------------|
| recomputed tokens                       | 1.21M        | 264K / 389K (-68% to -78%)   |
| recompute as share of resumed context   | 12.7%        | 3.2% / 3.9% (3-4x less)      |
| GPU prefill work                        | 1.67M tokens | 710K / 818K (-51% to -57%)   |
| resume latency p50                      | 20 ms        | 16 / 23 ms                   |
| resume latency p90                      | 194 ms       | 82 / 136 ms (-30% to -58%)   |
| resume latency p99                      | 1.26 s       | 0.64 / 2.12 s                |
| failed episodes                         | 0 / 32       | 0 / 32 in both runs          |
| trajectories / hour                     | 138          | 145 / 146                    |

### Some engineeering decisions for trajectory-engine are:

#### Copy on write:

Trajectory-Engine uses OS principle copy write-through. We have two copies one is HBM and other in Dram. Copying starts when request pauses for tool call. Hence when we have to free its copy in HBM. it does instant with o(1) similarly as Dram copy is there. if tool call is shorter then KV already is in HBM adds no latency for fetching from Dram, at next tool pause only new pages will be appended to its Dram copy.

#### Dynamic PD-Disaggregation:

The most interesting decision is different foundational layout then using classic PD disaggregation mechanism. Standard PD disaggregation allocates some gpu's for prefill and some for Decode. This works well for classic chat rollout.

For agents, Prefill happens on every turns with prefilling on long kv history. In trajectory engine data have to move from prefill gpu to decode and vice versa. Decode in agentic trajectory is short with long phase of tool wait. This forces us to change layout.

Trajectory-Engine uses layout where every gpu being uses as Prefill and Decode dynamically with no fixed parity.

---

Transfer-Engine provides zero copy data transfer across inter and intra node while third piece Store-Engine handles distriubted storage for PD disaggregation.

> [in detail understanding for both is discussed in blog: https://sachinnchaudhary.github.io/SunLight.html]

### Benchmarks:

*Measured on Modal: 2x H100 SXM for GPU paths, a CPU container for host paths and the Store.*

#### Transfer-Engine, GPU paths (`--transport=cuda`)

| path                         | 64 KB blocks | 4 MB blocks | 64 MB blocks | ceiling              |
|------------------------------|--------------|-------------|--------------|----------------------|
| pinned host -> HBM           | 10.3 GB/s    | 51.9 GB/s   | 52.1 GB/s    | PCIe Gen5 x16 ~55-58 |
| HBM -> pinned host           | 10.2 GB/s    | 50.1 GB/s   | 48.4 GB/s    | PCIe Gen5 x16 ~55-58 |
| pageable host -> HBM         | 5.5 GB/s     | 7.4 GB/s    | 6.5 GB/s     | bounce-buffer bound  |
| GPU0 -> GPU1                 | 7.2 GB/s     | 220 GB/s    | 238 GB/s     | NVLink               |
| within one GPU               | 7.8 GB/s     | 396 GB/s    | 500 GB/s     | HBM3                 |

#### Transfer-Engine, host paths

| transport          | 4 KB latency p50 / p99 | 1 MB bandwidth (write / read) |
|--------------------|------------------------|-------------------------------|
| local (4 workers)  | 15.2 / 30.6 us         | 41.0 / 34.7 GB/s              |
| memcpy (1 thread)  | 0.1 / 0.1 us           | 14.9 / 14.4 GB/s              |
| tcp (loopback)     | 81.6 / 200.8 us        | 7.5 / 7.4 GB/s                |

#### Store-Engine Put/Get (tcp loopback, 2 storage nodes, 4 threads)

| value x batch   | put obj/s | put GB/s | get obj/s | get GB/s | limited by          |
|-----------------|-----------|----------|-----------|----------|---------------------|
| 4 KB x 32       | 18,129    | 0.07     | 19,107    | 0.08     | Master round trips  |
| 64 KB x 16      | 17,089    | 1.12     | 17,243    | 1.13     | Master round trips  |
| 1 MB x 8        | 3,591     | 3.77     | 3,752     | 3.93     | bandwidth (tcp)     |
| 4 MB x 4        | 707       | 2.96     | 943       | 3.96     | bandwidth (tcp)     |
| 1 MB x 8, 2 rep | 1,632     | 3.42     | 3,762     | 3.94     | puts write twice    |
