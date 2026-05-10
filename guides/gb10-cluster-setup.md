# Dell Pro Max GB10 / NVIDIA GB10 Cluster Setup

0. **Purpose** 

This project builds a self-contained local AI infrastructure lab for training, inference, networking, storage, and distributed systems research. The lab combines different hardware platforms, including Apple Mac Studio Ultra clusters and Dell Pro Max GB10 / NVIDIA GB10 systems, to evaluate how heterogeneous compute can be used effectively for real AI workloads.

The goal is not only to benchmark hardware, but to understand how mixed-vendor systems behave under practical workloads: distributed training, fine-tuning, inference serving, KV-cache prefill, shared NVMe over RDMA, and workload placement across devices with different memory, bandwidth, precision, and quantization characteristics.

Over time, we will publish additional setup guides as more configurations are validated. The broader objective is to develop repeatable methods and automation that understand hardware bottlenecks, optimize workload placement, and make heterogeneous AI systems reproducible, measurable, and useful in practice.

**Sharing this architecture diagram for reference: This is v0.1 setup (deprecated)**

```
┌────────────────────────────────────────────────────────────────────┐
│                  Case Management UI (existing)                     │
│                  Analyst feedback / recipe authoring               │
└──────────────────────────┬─────────────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────────────────┐
│                  Backend (case-manager)                            │
│  - Recipe builder                                                  │
│  - Corpus materializer (analyst feedback → training jsonl)         │
│  - Recipe registry                                                 │
└──────────────────────────┬─────────────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────────────────┐
│                  Training Dispatch Service                         │
│  - Recipe validator (negative ratios, schema, lineage)             │
│  - Memory budget estimator                                         │
│  - Node allocator (size-based, mesh-aware)                         │
│  - YAML/script emitter (substrate-specific)                        │
│  - Pre-launch verification (NCCL, drivers, fabric)                 │
│  - SSH-based multi-node launch                                     │
│  - Inference-plane drain coordinator                               │
└──────────────────────────┬─────────────────────────────────────────┘
                           │ 
                           │
        ┌──────────────────┼──────────────────┬──────────────────┐
        ▼                  ▼                  ▼                  ▼
┌────────────┐    ┌────────────┐    ┌────────────┐    ┌────────────┐
│  Spark A1  │    │  Spark A2  │    │  Spark B1  │    │  Spark B2  │
│  GB10      │----│  GB10      │    │  GB10      │----│  GB10      │
│  128 GB    │    │  128 GB    │    │  128 GB    │    │  128 GB    │
└──────┬─────┘    └──────┬─────┘    └──────┬─────┘    └──────┬─────┘
       │                 │                 │                 │
       └─────────────────┴────────┬────────┴─────────────────┘
                                  │
                            ┌─────▼─────┐
                            │ MikroTik  │
                            │ 400G mesh │-----------------------------┐
                            │ ~24 GB/s  │                             |
                            └─────┬─────┘                             |
                                  │                                   |
                                  ▼                                   |
        ┌─────────────────────────────────────────────────────-┐      |
        │                Shared storage (NFS)                  │      |
        │  - /mnt/training/runs/{run_id}/                      │      |
        │  - /mnt/training/checkpoints/                        │      |
        │  - /mnt/training/corpora/                            │      |
        └──────────────────────┬───────────────────────────────┘      |
                               │                                      |
        ┌──────────────────────▼───────────────────────────────-┐     |
        │                 Post-training pipeline                │     |
        │  - Eval gym (run against held-out + OOD)              │     |
        │  - A/B vs current production                          │     |
        │  - Format conversion (safetensors → MLX, GGUF)        │     |
        │  - Lineage card emission                              │     |
        └──────────────────────┬───────────────────────────────-┘     |
                               │                                      |
                               ▼                                      |
        ┌──────────────────────────────────────────────────────-┐     |
        │   Inference Plane (5× Mac Studio Ultra, separate)     │     |
        │   MLX + vLLM; orchestrated independently (T5 & Ctx-7) │───--┘     
        └──────────────────────────────────────────────────────-┘

   Tracking: ML flow (separate node, air-gapped, system of record)
```

This is a shareable operator runbook for building a Dell Pro Max GB10 / NVIDIA GB10 cluster with ConnectX-7 networking, RoCE, NCCL, Open MPI, and a MikroTik CRS812-class switch.

It is organized in two phases:

1. **2x2 direct setup** — two independent two-node GB10 pairs. This is the easiest way to prove the nodes, CX7 ports, RoCE, SSH, Open MPI, and NCCL before involving the switch.
2. **Four-node MikroTik switched setup** — all four GB10 nodes through the MikroTik switch using QSFP-DD 400G to 2x200G QSFP56 breakout cabling.

The main caveats that saved time in this setup:

- Validate one rail first, then merge rails.
- Use unique hostnames per fabric rail. Do not map the same name to multiple fabric IPs.
- On these GB10 nodes, the management NIC and `enp1s0f0np0` may expose the same MAC address. Override the fabric MAC on `enp1s0f0np0`.
- On MikroTik CRS switches, separate software bridges can work but may not be hardware-offloaded. If you see about 10G instead of 100G+ on 200G links, check for the `H` hardware-offload flag.
- For the MikroTik setup, the working pattern was **one hardware-offloaded bridge** plus **untagged VLAN/PVID membership**, not a separate bridge per rail.
- VLAN access ports do not require Linux VLAN interfaces. The hosts can remain untagged; the switch applies the PVID internally.
- When using `mpirun` with `-H`, ensure that the IP addresses used are the fabric IPs, not the management IPs.
- After installing NCCL, inspect the settings in `.conf` files and ensure they match your expected configuration (Mine had some issues with the default settings; covered in below section).
- `mpirun -H 10.10.x.x` controls rank launch, but it does not by itself force NCCL onto that NIC. Pin both Open MPI and NCCL interfaces.

---

## Hardware used

- Four Dell Pro Max GB10 / NVIDIA GB10 nodes
- ConnectX-7 Ethernet/RoCE ports
- MikroTik CRS812-8DS-2DQ-2DDQ switch
- QSFP-DD 400G to 2x200G QSFP56 DAC breakout cables
- 200G/400G DAC cabling
- Ubuntu-based GB10 OS image
- Open MPI
- NCCL built from source
- `nccl-tests`
- `iperf3`

The exact switch port names in this document are from one working setup. Confirm your own breakout map with MikroTik `monitor` output and traffic counters.

---

## IP plan

Management stays on the normal LAN. Fabric networks are static, unrouted, jumbo-frame networks.

| Node | Hostname | Management IP | Rail 1 | Rail 2 | Rail 3 | Rail 4 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `promaxgb10-1` | `192.168.50.195` | `10.10.10.1` | `10.10.11.1` | `10.10.13.1` | `10.10.12.1` |
| 2 | `promaxgb10-2` | `192.168.50.171` | `10.10.10.2` | `10.10.11.2` | `10.10.13.2` | `10.10.12.2` |
| 3 | `promaxgb10-3` | `192.168.50.198` | `10.10.10.3` | `10.10.11.3` | `10.10.13.3` | `10.10.12.3` |
| 4 | `promaxgb10-4` | `192.168.50.146` | `10.10.10.4` | `10.10.11.4` | `10.10.13.4` | `10.10.12.4` |

Interface mapping used in this setup:

| Linux interface | RDMA device | Typical use |
|---|---|---|
| `enp1s0f1np1` | `rocep1s0f1` | 2x2 direct rail 1 / `10.10.10.x` |
| `enP2p1s0f1np1` | `roceP2p1s0f1` | 2x2 direct rail 2 / `10.10.11.x` |
| `enp1s0f0np0` | `rocep1s0f0` | MikroTik switched rail / `10.10.13.x` |
| `enP2p1s0f0np0` | `roceP2p1s0f0` | MikroTik switched rail / `10.10.12.x` |

Confirm on every node:

```bash
ibdev2netdev
rdma link show
```

Expected shape:

```text
rocep1s0f0 port 1 ==> enp1s0f0np0
rocep1s0f1 port 1 ==> enp1s0f1np1
roceP2p1s0f0 port 1 ==> enP2p1s0f0np0
roceP2p1s0f1 port 1 ==> enP2p1s0f1np1
```

## Recommended

- Upgrade firmware on the GB10 nodes and the MikroTik switch to the latest versions. This can resolve many connectivity and performance issues. Dell publish guides and firmware on their website.
- Re-install GB10 Ubuntu if you haven't already. This ensures a clean slate and avoids any potential issues with the existing installation, and ensures you're starting with a known good state. Dell have guides for this on their website.
- Some of this guide also draws on information from the Dell support forums and other community resources, that are pre-requisites for a successful setup.
- Add the GB10 nodes and the MikroTik switch to your patch management system to keep them up to date.
---

# Part 1: Base GB10 node setup

Run this section on every node before choosing either the 2x2 direct setup or the four-node MikroTik setup.

## 1. Update OS and firmware


> [!NOTE]
> This step is optional, but recommended to ensure you're starting with a known good state.

**packaged NCCL libraries**

```
wget https://developer.download.nvidia.com/compute/machine-learning/repos/ubuntu2004/sbsa/libnccl2_2.8.3-1+cuda11.2_arm64.deb
wget https://developer.download.nvidia.com/compute/machine-learning/repos/ubuntu2004/sbsa/libnccl-dev_2.8.3-1+cuda11.2_arm64.deb
sudo dpkg -i libnccl2_2.8.3-1+cuda11.2_arm64.deb libnccl-dev_2.8.3-1+cuda11.2_arm64.deb
```

- There are some quirks between Dell and NVIDIA setups ensure to read the Dell manual websites and community forums for the latest information. For example, the NCCL libraries may need to be installed from source or from a different repository. GDRDMA is another example of this.

```bash
sudo apt update
sudo apt upgrade -y
sudo fwupdmgr refresh
sudo fwupdmgr upgrade
sudo reboot
```

After reboot, reconnect to the node.

## 2. Set hostnames

Run the matching command on each node.

```bash
# Node 1
sudo hostnamectl set-hostname promaxgb10-1

# Node 2
sudo hostnamectl set-hostname promaxgb10-2

# Node 3
sudo hostnamectl set-hostname promaxgb10-3

# Node 4
sudo hostnamectl set-hostname promaxgb10-4
```

Verify:

```bash
hostnamectl
```

## 3. Prepare the `gb10` cluster user

Use a common account for SSH, MPI launch, NCCL builds, and tests.

```bash
sudo adduser gb10
sudo usermod -aG sudo,docker,video,render gb10
```

Log out and back in as `gb10` before continuing.

## 4. Configure static fabric IPs and MTU 9000

Create `/etc/netplan/41-cx7-static.yaml` on each node.

Important caveat: on the tested GB10 nodes, `enP7s7` and `enp1s0f0np0` exposed the same MAC address. The examples below assign a unique locally administered MAC to `enp1s0f0np0` on each node.

### Node 1

```bash
sudo tee /etc/netplan/41-cx7-static.yaml > /dev/null <<'EOF'
network:
  version: 2
  renderer: NetworkManager
  ethernets:
    enp1s0f0np0:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.13.1/24]
      mtu: 9000
      macaddress: 02:10:10:13:00:01
    enP2p1s0f0np0:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.12.1/24]
      mtu: 9000
    enp1s0f1np1:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.10.1/24]
      mtu: 9000
    enP2p1s0f1np1:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.11.1/24]
      mtu: 9000
EOF
sudo chmod 600 /etc/netplan/41-cx7-static.yaml
sudo netplan apply
```

### Node 2

```bash
sudo tee /etc/netplan/41-cx7-static.yaml > /dev/null <<'EOF'
network:
  version: 2
  renderer: NetworkManager
  ethernets:
    enp1s0f0np0:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.13.2/24]
      mtu: 9000
      macaddress: 02:10:10:13:00:02
    enP2p1s0f0np0:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.12.2/24]
      mtu: 9000
    enp1s0f1np1:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.10.2/24]
      mtu: 9000
    enP2p1s0f1np1:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.11.2/24]
      mtu: 9000
EOF
sudo chmod 600 /etc/netplan/41-cx7-static.yaml
sudo netplan apply
```

### Node 3

```bash
sudo tee /etc/netplan/41-cx7-static.yaml > /dev/null <<'EOF'
network:
  version: 2
  renderer: NetworkManager
  ethernets:
    enp1s0f0np0:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.13.3/24]
      mtu: 9000
      macaddress: 02:10:10:13:00:03
    enP2p1s0f0np0:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.12.3/24]
      mtu: 9000
    enp1s0f1np1:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.10.3/24]
      mtu: 9000
    enP2p1s0f1np1:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.11.3/24]
      mtu: 9000
EOF
sudo chmod 600 /etc/netplan/41-cx7-static.yaml
sudo netplan apply
```

### Node 4

```bash
sudo tee /etc/netplan/41-cx7-static.yaml > /dev/null <<'EOF'
network:
  version: 2
  renderer: NetworkManager
  ethernets:
    enp1s0f0np0:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.13.4/24]
      mtu: 9000
      macaddress: 02:10:10:13:00:04
    enP2p1s0f0np0:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.12.4/24]
      mtu: 9000
    enp1s0f1np1:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.10.4/24]
      mtu: 9000
    enP2p1s0f1np1:
      dhcp4: false
      dhcp6: false
      addresses: [10.10.11.4/24]
      mtu: 9000
EOF
sudo chmod 600 /etc/netplan/41-cx7-static.yaml
sudo netplan apply
```

Verify on every node:

```bash
ip -br link
ip -br addr
ibdev2netdev
rdma link show
```

## 5. Configure `/etc/hosts`

Use unique aliases per rail. Avoid mapping the same alias to multiple IPs.

This block replaces any previous GB10 cluster block and is safe to rerun.

```bash
cat > /tmp/gb10-hosts-block <<'EOF'
# BEGIN GB10 internal cluster

# Management network
192.168.50.195 promaxgb10-1 promaxgb10-1-mgmt
192.168.50.171 promaxgb10-2 promaxgb10-2-mgmt
192.168.50.198 promaxgb10-3 promaxgb10-3-mgmt
192.168.50.146 promaxgb10-4 promaxgb10-4-mgmt

# CX7 rail 1 / direct 2x2 fabric / 10.10.10.0/24
10.10.10.1 promaxgb10-1-fabric1 promaxgb10-1-rail1
10.10.10.2 promaxgb10-2-fabric1 promaxgb10-2-rail1
10.10.10.3 promaxgb10-3-fabric1 promaxgb10-3-rail1
10.10.10.4 promaxgb10-4-fabric1 promaxgb10-4-rail1

# CX7 rail 2 / direct 2x2 fabric / 10.10.11.0/24
10.10.11.1 promaxgb10-1-fabric2 promaxgb10-1-rail2
10.10.11.2 promaxgb10-2-fabric2 promaxgb10-2-rail2
10.10.11.3 promaxgb10-3-fabric2 promaxgb10-3-rail2
10.10.11.4 promaxgb10-4-fabric2 promaxgb10-4-rail2

# CX7 rail 3 / MikroTik switched fabric / 10.10.13.0/24
10.10.13.1 promaxgb10-1-fabric3 promaxgb10-1-rail3
10.10.13.2 promaxgb10-2-fabric3 promaxgb10-2-rail3
10.10.13.3 promaxgb10-3-fabric3 promaxgb10-3-rail3
10.10.13.4 promaxgb10-4-fabric3 promaxgb10-4-rail3

# CX7 rail 4 / MikroTik switched fabric / 10.10.12.0/24
10.10.12.1 promaxgb10-1-fabric4 promaxgb10-1-rail4
10.10.12.2 promaxgb10-2-fabric4 promaxgb10-2-rail4
10.10.12.3 promaxgb10-3-fabric4 promaxgb10-3-rail4
10.10.12.4 promaxgb10-4-fabric4 promaxgb10-4-rail4

# END GB10 internal cluster
EOF

sudo cp /etc/hosts /etc/hosts.bak.$(date +%Y%m%d-%H%M%S)
sudo awk '
  /# BEGIN GB10 internal cluster/ {skip=1; next}
  /# END GB10 internal cluster/ {skip=0; next}
  !skip {print}
' /etc/hosts | sudo tee /etc/hosts.new > /dev/null
cat /tmp/gb10-hosts-block | sudo tee -a /etc/hosts.new > /dev/null
sudo mv /etc/hosts.new /etc/hosts
```

Verify:

```bash
getent hosts promaxgb10-1
getent hosts promaxgb10-1-mgmt
getent hosts promaxgb10-1-fabric1
getent hosts promaxgb10-1-fabric2
getent hosts promaxgb10-1-fabric3
getent hosts promaxgb10-1-fabric4
```

## 6. Configure passwordless SSH

MPI uses SSH to launch remote ranks. Set up key-based SSH from the launch node to every target node included in `mpirun -H`.

Create a key if needed:

```bash
ssh-keygen -t ed25519 -C "gb10@$(hostname)"
```

From the node you launch from, copy the key to the target fabric names or IPs.

For 2x2 node 1 to node 2:

```bash
ssh-copy-id gb10@promaxgb10-2-fabric1
ssh-copy-id gb10@promaxgb10-2-fabric2
ssh gb10@promaxgb10-2-fabric1 hostname
ssh gb10@promaxgb10-2-fabric2 hostname
```

For 2x2 node 3 to node 4:

```bash
ssh-copy-id gb10@promaxgb10-4-fabric1
ssh-copy-id gb10@promaxgb10-4-fabric2
ssh gb10@promaxgb10-4-fabric1 hostname
ssh gb10@promaxgb10-4-fabric2 hostname
```

For the four-node test from node 1:

```bash
for h in promaxgb10-2-fabric3 promaxgb10-3-fabric3 promaxgb10-4-fabric3; do
  ssh-copy-id gb10@$h
  ssh gb10@$h hostname
done
```

Do not paste private keys into a shared guide. Public keys are normally not secret, but they are not needed in a public setup document either.

## 7. Install build tools, Open MPI, and iperf3

Run on all nodes:

```bash
sudo apt update
sudo apt install -y \
  build-essential \
  git \
  libopenmpi-dev \
  openmpi-bin \
  iperf3
```

## 8. Build NCCL from source

This setup used NCCL `v2.28.9-1` built for Blackwell/GB10. Build on every node, or build once and copy the same tree to every node.

```bash
rm -rf ~/nccl
git clone -b v2.28.9-1 https://github.com/NVIDIA/nccl.git ~/nccl
cd ~/nccl
make -j"$(nproc)" src.build \
  CUDA_HOME=/usr/local/cuda \
  NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"
```

Set runtime environment:

```bash
export CUDA_HOME="/usr/local/cuda"
export MPI_HOME="/usr/lib/aarch64-linux-gnu/openmpi"
export NCCL_HOME="$HOME/nccl/build"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$NCCL_HOME/lib:$CUDA_HOME/lib64:$MPI_HOME/lib:$LD_LIBRARY_PATH"
export CPATH="$NCCL_HOME/include:$CPATH"
export LIBRARY_PATH="$NCCL_HOME/lib:$LIBRARY_PATH"
```

Add the exports to `~/.bashrc` or source them before every test run.

## 9. Build `nccl-tests`

```bash
cd ~
rm -rf ~/nccl-tests
git clone https://github.com/NVIDIA/nccl-tests.git
cd ~/nccl-tests
make clean
make -j"$(nproc)" \
  MPI=1 \
  MPI_HOME=/usr/lib/aarch64-linux-gnu/openmpi \
  CUDA_HOME=/usr/local/cuda \
  NVCC_GENCODE="-diag-suppress 940"
```

Run a local smoke test:

```bash
cd ~/nccl-tests
env -u DISPLAY -u XAUTHORITY \
  NCCL_DEBUG=INFO \
  NCCL_DEBUG_SUBSYS=INIT,ENV \
  LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
  mpirun -np 1 \
  ./build/all_reduce_perf -b 8 -e 128M -f 2 -g 1
```

A clean local test should show `#wrong 0`.

---

# Part 2: 2x2 direct-connect setup

The 2x2 setup is the simplest milestone. It treats the four machines as two independent two-node clusters:

- Pair A: `promaxgb10-1` + `promaxgb10-2`
- Pair B: `promaxgb10-3` + `promaxgb10-4`

Use the `f1` interfaces for this direct-connect phase.

| Rail | Interface | RDMA HCA | Subnet |
|---|---|---|---|
| Rail 1 | `enp1s0f1np1` | `rocep1s0f1` | `10.10.10.0/24` |
| Rail 2 | `enP2p1s0f1np1` | `roceP2p1s0f1` | `10.10.11.0/24` |

## 2x2 physical cabling

Example pair A:

```text
promaxgb10-1 enp1s0f1np1   <-> promaxgb10-2 enp1s0f1np1    10.10.10.1/2
promaxgb10-1 enP2p1s0f1np1 <-> promaxgb10-2 enP2p1s0f1np1  10.10.11.1/2
```

Example pair B:

```text
promaxgb10-3 enp1s0f1np1   <-> promaxgb10-4 enp1s0f1np1    10.10.10.3/4
promaxgb10-3 enP2p1s0f1np1 <-> promaxgb10-4 enP2p1s0f1np1  10.10.11.3/4
```

## 2x2 validation checklist

On each node:

```bash
ip -br addr | egrep '10.10.10|10.10.11|enp1s0f1np1|enP2p1s0f1np1'
ibdev2netdev
rdma link show
show_gids | egrep 'rocep1s0f1|roceP2p1s0f1|10.10.10|10.10.11'
```

From node 1 to node 2:

```bash
ping -c 3 10.10.10.2
ping -c 3 10.10.11.2
ping -M do -s 8972 -c 3 10.10.10.2
ping -M do -s 8972 -c 3 10.10.11.2
```

From node 3 to node 4:

```bash
ping -c 3 10.10.10.4
ping -c 3 10.10.11.4
ping -M do -s 8972 -c 3 10.10.10.4
ping -M do -s 8972 -c 3 10.10.11.4
```

For MTU 9000, `ping -M do -s 8972` should pass because 8972 bytes payload plus IPv4/ICMP headers equals a 9000-byte frame.

## 2x2 iperf3 test

Start servers on the target node. Example: node 4.

```bash
pkill iperf3 2>/dev/null || true
iperf3 -s -D -B 10.10.10.4 -p 5201
iperf3 -s -D -B 10.10.11.4 -p 5202
```

Run clients from source node. Example: node 3.

```bash
rm -f /tmp/iperf_rail*.log

iperf3 -c 10.10.10.4 -B 10.10.10.3 -p 5201 -P 16 -t 30 -Z > /tmp/iperf_rail1.log &
iperf3 -c 10.10.11.4 -B 10.10.11.3 -p 5202 -P 16 -t 30 -Z > /tmp/iperf_rail2.log &

wait
grep '\[SUM\].*sender' /tmp/iperf_rail*.log
```

Stop servers when done:

```bash
pkill iperf3 2>/dev/null || true
```

## 2x2 single-rail NCCL test

Example: node 3 to node 4 over rail 2.

```bash
env -u DISPLAY -u XAUTHORITY \
mpirun -np 2 -H 10.10.11.3:1,10.10.11.4:1 \
  --bind-to none \
  --map-by slot \
  --mca plm_rsh_agent "ssh -x -o ForwardX11=no -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no" \
  --mca oob_tcp_if_include enP2p1s0f1np1 \
  --mca btl_tcp_if_include enP2p1s0f1np1 \
  --mca pml ob1 \
  --mca btl self,tcp \
  -x PATH="$CUDA_HOME/bin:$PATH" \
  -x LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
  -x CUDA_HOME="$CUDA_HOME" \
  -x NCCL_HOME="$NCCL_HOME" \
  -x NCCL_NET=IB \
  -x NCCL_IB_DISABLE=0 \
  -x NCCL_DEBUG=INFO \
  -x NCCL_DEBUG_SUBSYS=INIT,ENV,NET \
  -x NCCL_IB_HCA=roceP2p1s0f1 \
  -x NCCL_IB_GID_INDEX=3 \
  -x NCCL_IB_ROCE_VERSION_NUM=2 \
  -x NCCL_SOCKET_IFNAME=enP2p1s0f1np1 \
  -x NCCL_SOCKET_FAMILY=AF_INET \
  -x NCCL_CROSS_NIC=0 \
  ~/nccl-tests/build/all_reduce_perf -b 1G -e 16G -f 2 -g 1
```

## 2x2 dual-rail NCCL test

Example: node 3 to node 4 over rails 1 and 2.

```bash
env -u DISPLAY -u XAUTHORITY \
mpirun -np 2 -H 10.10.11.3:1,10.10.11.4:1 \
  --bind-to none \
  --map-by slot \
  --mca plm_rsh_agent "ssh -x -o ForwardX11=no -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no" \
  --mca oob_tcp_if_include enP2p1s0f1np1 \
  --mca btl_tcp_if_include enP2p1s0f1np1 \
  --mca pml ob1 \
  --mca btl self,tcp \
  -x PATH="$CUDA_HOME/bin:$PATH" \
  -x LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
  -x CUDA_HOME="$CUDA_HOME" \
  -x NCCL_HOME="$NCCL_HOME" \
  -x NCCL_NET=IB \
  -x NCCL_IB_DISABLE=0 \
  -x NCCL_DEBUG=INFO \
  -x NCCL_DEBUG_SUBSYS=INIT,ENV,NET \
  -x NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1 \
  -x NCCL_IB_GID_INDEX=3 \
  -x NCCL_IB_ROCE_VERSION_NUM=2 \
  -x NCCL_SOCKET_IFNAME=enp1s0f1np1,enP2p1s0f1np1 \
  -x NCCL_SOCKET_FAMILY=AF_INET \
  -x NCCL_CROSS_NIC=1 \
  -x NCCL_IB_MERGE_NICS=1 \
  -x NCCL_IB_QPS_PER_CONNECTION=4 \
  ~/nccl-tests/build/all_reduce_perf -b 1G -e 16G -f 2 -g 1
```

Success signals:

```text
NCCL INFO Using network IB
NCCL INFO Connected all rings
#wrong 0
```

If `GDR 0` appears, GPUDirect RDMA is not active for that run. That is useful to know, but it is not automatically a failure.

---

# Part 3: Four-node MikroTik switched setup

The four-node setup connects the GB10 nodes through the MikroTik switch using QSFP-DD 400G to 2x200G QSFP56 breakout cabling.

Critical discovery: separate per-fabric MikroTik bridges worked functionally but did not show the `H` hardware-offload flag and capped throughput around 10G. The working high-throughput setup used the main hardware-offloaded bridge plus untagged VLAN/PVID membership.

## 4-node physical/logical switch map

Working active MikroTik logical ports:

| Node | MikroTik logical port | Port MTU | L2MTU | PVID used | Notes |
|---|---|---:|---:|---:|---|
| `promaxgb10-1` | `qsfp56-dd-1-1` | 9000 | 9570 | 13 | active 200G-class logical pipe |
| `promaxgb10-2` | `qsfp56-dd-1-5` | 9000 | 9570 | 13 | active 200G-class logical pipe |
| `promaxgb10-3` | `qsfp56-dd-2-1` | 9000 | 9570 | 13 | active 200G-class logical pipe |
| `promaxgb10-4` | `qsfp56-dd-2-5` | 9000 | 9570 | 13 | active 200G-class logical pipe |

Your switch may expose a different logical map depending on breakout mode and cable placement. Confirm with:

```routeros
/interface ethernet monitor qsfp56-dd-1-1,qsfp56-dd-1-5,qsfp56-dd-2-1,qsfp56-dd-2-5 once
/interface monitor-traffic qsfp56-dd-1-1,qsfp56-dd-1-5,qsfp56-dd-2-1,qsfp56-dd-2-5
```

## 4-node MikroTik configuration

Use Safe Mode or console access before changing VLAN filtering. Save a backup first.

```routeros
/export hide-sensitive file=before-gb10-fabric
/system backup save name=before-gb10-fabric
```

Set MTU and L2MTU on the active fabric ports:

```routeros
/interface ethernet set qsfp56-dd-1-1 l2mtu=9570 mtu=9000
/interface ethernet set qsfp56-dd-1-5 l2mtu=9570 mtu=9000
/interface ethernet set qsfp56-dd-2-1 l2mtu=9570 mtu=9000
/interface ethernet set qsfp56-dd-2-5 l2mtu=9570 mtu=9000
```

Move the fabric ports onto the existing hardware-offloaded bridge as untagged access ports with `pvid=13`.

```routeros
/interface bridge port remove [find interface=qsfp56-dd-1-1]
/interface bridge port remove [find interface=qsfp56-dd-1-5]
/interface bridge port remove [find interface=qsfp56-dd-2-1]
/interface bridge port remove [find interface=qsfp56-dd-2-5]

/interface bridge port add bridge=bridge interface=qsfp56-dd-1-1 pvid=13 hw=yes
/interface bridge port add bridge=bridge interface=qsfp56-dd-1-5 pvid=13 hw=yes
/interface bridge port add bridge=bridge interface=qsfp56-dd-2-1 pvid=13 hw=yes
/interface bridge port add bridge=bridge interface=qsfp56-dd-2-5 pvid=13 hw=yes
```

Create the untagged VLAN membership:

```routeros
/interface bridge vlan add bridge=bridge vlan-ids=13 untagged=qsfp56-dd-1-1,qsfp56-dd-1-5,qsfp56-dd-2-1,qsfp56-dd-2-5
```

Enable VLAN filtering only after management access is protected and your management port/VLAN is correct:

```routeros
/interface bridge set bridge vlan-filtering=yes
```

Verify the `H` flag:

```routeros
/interface bridge port print where interface~"qsfp56-dd-1-1|qsfp56-dd-1-5|qsfp56-dd-2-1|qsfp56-dd-2-5"
```

You want output shaped like this:

```text
Flags: H - HW-OFFLOAD
 #   INTERFACE      BRIDGE  HW   PVID  FRAME-TYPES
34 H qsfp56-dd-1-1  bridge  yes  13    admit-all
35 H qsfp56-dd-1-5  bridge  yes  13    admit-all
36 H qsfp56-dd-2-1  bridge  yes  13    admit-all
37 H qsfp56-dd-2-5  bridge  yes  13    admit-all
```

Verify learned MACs and live link state:

```routeros
/interface bridge host print where interface~"qsfp56-dd-1-1|qsfp56-dd-1-5|qsfp56-dd-2-1|qsfp56-dd-2-5"
/interface ethernet monitor qsfp56-dd-1-1,qsfp56-dd-1-5,qsfp56-dd-2-1,qsfp56-dd-2-5 once
/interface ethernet print stats where name~"qsfp56-dd-1-1|qsfp56-dd-1-5|qsfp56-dd-2-1|qsfp56-dd-2-5"
```

Save the working configuration:

```routeros
/export hide-sensitive file=cluster-4node-200g-fabric-working
/system backup save name=cluster-4node-200g-fabric-working
```

## Why not a separate bridge per rail?

A separate bridge such as `br-fabric-13` can pass traffic, but in the working setup it did not show the `H` flag and throughput was limited to roughly 10G with many retransmits. After moving the same ports to the main bridge with PVID 13 and verifying `H`, throughput jumped to 100G+ and then near 200G-class switch port utilization.

The goal is not merely:

```text
hw=yes
```

The goal is:

```text
H flag visible on the bridge port
```

## VLAN overhead caveat

The GB10 hosts do not need Linux VLAN interfaces in this setup. The ports are untagged access ports. The switch applies PVID 13 internally, so the host still sends normal Ethernet frames on `enp1s0f0np0` and `enP2p1s0f0np0`.

A tagged VLAN trunk adds a 4-byte 802.1Q header, but this design does not require host-side tagging. With switch L2MTU set to 9570 and host MTU set to 9000, there is enough headroom either way.

## Four-node fabric reachability tests

From node 1, test rail 3:

```bash
for ip in 10.10.13.2 10.10.13.3 10.10.13.4; do
  echo "=== $ip ==="
  ip route get "$ip"
  ping -c 3 "$ip"
  ping -M do -s 8972 -c 3 "$ip"
done
```

If using rail 4 as a second IP fabric on the same hardware-offloaded VLAN, test it too:

```bash
for ip in 10.10.12.2 10.10.12.3 10.10.12.4; do
  echo "=== $ip ==="
  ip route get "$ip"
  ping -c 3 "$ip"
  ping -M do -s 8972 -c 3 "$ip"
done
```

If `ip neigh show <peer>` reports `FAILED`, the issue is L2/VLAN/port membership, not NCCL.

## Four-node iperf3 test

Start servers on nodes 2, 3, and 4. Example on each target:

```bash
pkill iperf3 2>/dev/null || true
iperf3 -s -D -B 10.10.13.X -p 5213
```

From node 1, run:

```bash
rm -f /tmp/iperf_fabric3_*.log

iperf3 -c 10.10.13.2 -B 10.10.13.1 -p 5213 -P 16 -t 30 -Z > /tmp/iperf_fabric3_n2.log &
iperf3 -c 10.10.13.3 -B 10.10.13.1 -p 5213 -P 16 -t 30 -Z > /tmp/iperf_fabric3_n3.log &
iperf3 -c 10.10.13.4 -B 10.10.13.1 -p 5213 -P 16 -t 30 -Z > /tmp/iperf_fabric3_n4.log &

wait
grep '\[SUM\].*receiver' /tmp/iperf_fabric3_*.log
```

On the switch, watch the fabric ports:

```routeros
/interface monitor-traffic qsfp56-dd-1-1,qsfp56-dd-1-5,qsfp56-dd-2-1,qsfp56-dd-2-5
```

A known-good switched run showed approximately 193G per active logical switch port under load.

## Four-node single-rail NCCL test

Start with one RoCE rail before merging rails.

```bash
env -u DISPLAY -u XAUTHORITY \
mpirun -np 4 \
  -H 10.10.13.1:1,10.10.13.2:1,10.10.13.3:1,10.10.13.4:1 \
  --bind-to none \
  --map-by slot \
  --mca plm_rsh_agent "ssh -x -o ForwardX11=no -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no" \
  --mca oob_tcp_if_include enp1s0f0np0 \
  --mca btl_tcp_if_include enp1s0f0np0 \
  --mca btl ^openib \
  -x PATH="$CUDA_HOME/bin:$PATH" \
  -x LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
  -x CUDA_HOME="$CUDA_HOME" \
  -x NCCL_HOME="$NCCL_HOME" \
  -x DISPLAY= \
  -x XAUTHORITY= \
  -x NCCL_NET=IB \
  -x NCCL_IB_DISABLE=0 \
  -x NCCL_DEBUG=INFO \
  -x NCCL_DEBUG_SUBSYS=INIT,NET \
  -x NCCL_IB_HCA=rocep1s0f0 \
  -x NCCL_IB_GID_INDEX=3 \
  -x NCCL_IB_ROCE_VERSION_NUM=2 \
  -x NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  -x NCCL_SOCKET_FAMILY=AF_INET \
  -x NCCL_CROSS_NIC=0 \
  -x NCCL_IB_MERGE_NICS=0 \
  -x NCCL_IB_QPS_PER_CONNECTION=4 \
  ~/nccl-tests/build/all_reduce_perf -b 1G -e 16G -f 2 -g 1
```

Look for:

```text
Bootstrap: Using enp1s0f0np0:10.10.13.x
NET/IB : Using [0]rocep1s0f0:1/RoCE
Using network IB
Connected all rings
#wrong 0
```

## Four-node dual-rail NCCL test

After the single rail passes, merge both f0 RoCE devices.

```bash
env -u DISPLAY -u XAUTHORITY \
mpirun -np 4 \
  -H 10.10.13.1:1,10.10.13.2:1,10.10.13.3:1,10.10.13.4:1 \
  --bind-to none \
  --map-by slot \
  --mca plm_rsh_agent "ssh -x -o ForwardX11=no -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no" \
  --mca oob_tcp_if_include enp1s0f0np0 \
  --mca btl_tcp_if_include enp1s0f0np0 \
  --mca btl ^openib \
  -x PATH="$CUDA_HOME/bin:$PATH" \
  -x LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
  -x CUDA_HOME="$CUDA_HOME" \
  -x NCCL_HOME="$NCCL_HOME" \
  -x DISPLAY= \
  -x XAUTHORITY= \
  -x NCCL_NET=IB \
  -x NCCL_IB_DISABLE=0 \
  -x NCCL_DEBUG=INFO \
  -x NCCL_DEBUG_SUBSYS=INIT,NET \
  -x NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 \
  -x NCCL_IB_GID_INDEX=3 \
  -x NCCL_IB_ROCE_VERSION_NUM=2 \
  -x NCCL_SOCKET_IFNAME=enp1s0f0np0,enP2p1s0f0np0 \
  -x NCCL_SOCKET_FAMILY=AF_INET \
  -x NCCL_CROSS_NIC=1 \
  -x NCCL_IB_MERGE_NICS=1 \
  -x NCCL_IB_QPS_PER_CONNECTION=4 \
  ~/nccl-tests/build/all_reduce_perf -b 1G -e 16G -f 2 -g 1
```

Do not add `NCCL_NET_PLUGIN=false`. That makes NCCL look for a fake plugin named `libnccl-net-false.so`. If you are using NCCL internal IB/RoCE, omit `NCCL_NET_PLUGIN`.

---

# Troubleshooting reference

## Interface is up but has no carrier

```bash
ip -br link
ip -br addr
```

If an interface is `UP` but shows `NO-CARRIER`, the switch-side logical split, cable mapping, peer port, or breakout mode is wrong. In the working setup, two ports initially had no carrier until the switch logical halves were configured correctly.

## Jumbo ping fails

Check all three layers:

```bash
ip -br addr
ip link show <interface>
```

```routeros
/interface ethernet print detail where name~"qsfp56-dd"
/interface bridge port print
/interface bridge print detail
```

Linux host MTU should be 9000. MikroTik fabric port MTU should be 9000 and L2MTU should have enough headroom, such as 9570.

## Ping says `Destination Host Unreachable`

This is usually ARP/L2, not MTU.

```bash
ip route get <peer-ip>
ip neigh show <peer-ip>
```

If the neighbor entry is `FAILED` or `INCOMPLETE`, check switch PVID/VLAN membership and whether the peer port is in the same L2 domain.

## MikroTik says `hw=yes` but performance is around 10G

Check for the `H` flag:

```routeros
/interface bridge port print where interface~"qsfp56-dd"
```

`hw=yes` means hardware offload is allowed. The visible `H` flag means hardware offload is active. In the working setup, the non-H bridge path worked but capped around 10G with retransmits. Moving the ports to the main bridge with PVID 13 produced the expected high-throughput path.

## `rx-too-long` or `rx-error-events` increases on MikroTik

Clear counters, run a controlled jumbo ping or iperf test, and check again:

```routeros
/interface ethernet reset-counters [find where name="qsfp56-dd-1-1"]
/interface ethernet reset-counters [find where name="qsfp56-dd-1-5"]
/interface ethernet print stats where name~"qsfp56-dd-1-1|qsfp56-dd-1-5"
```

If `rx-too-long` increases during the test, your MTU/L2MTU path is still wrong.

## NCCL uses the wrong rail

`mpirun -H 10.10.13.x` controls where MPI launches ranks. It does not by itself force NCCL to use the matching NIC. Pin both MPI and NCCL:

```bash
--mca oob_tcp_if_include enp1s0f0np0
--mca btl_tcp_if_include enp1s0f0np0
-x NCCL_SOCKET_IFNAME=enp1s0f0np0
-x NCCL_IB_HCA=rocep1s0f0
```

For the other f0 rail:

```bash
-x NCCL_SOCKET_IFNAME=enP2p1s0f0np0
-x NCCL_IB_HCA=roceP2p1s0f0
```

For f1 direct rails:

```bash
-x NCCL_SOCKET_IFNAME=enp1s0f1np1,enP2p1s0f1np1
-x NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1
```

## Check GID index

This setup used `NCCL_IB_GID_INDEX=3`, which corresponded to RoCE v2 for the IPv4 fabric address in the working environment. Confirm on your nodes:

```bash
show_gids
```

Choose the index where the interface is the intended netdev and the type is v2.

## X11 authorization warnings

If you see:

```text
Authorization required, but no authorization protocol specified
```

clean up the launch environment:

```bash
env -u DISPLAY -u XAUTHORITY mpirun ...
```

and use SSH without X forwarding:

```bash
--mca plm_rsh_agent "ssh -x -o ForwardX11=no -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no"
```

## Runtime loads the wrong NCCL

Check each node:

```bash
ldd ~/nccl-tests/build/all_reduce_perf | grep -i nccl
```

Make sure `LD_LIBRARY_PATH` is exported and forwarded through MPI:

```bash
-x LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
```

## Save known-good states

On the MikroTik:

```routeros
/export hide-sensitive file=cluster-4node-200g-fabric-working
/system backup save name=cluster-4node-200g-fabric-working
```

On each Linux node:

```bash
mkdir -p ~/gb10-cluster-state
ip -br addr > ~/gb10-cluster-state/ip-br-addr.txt
ip -br link > ~/gb10-cluster-state/ip-br-link.txt
ibdev2netdev > ~/gb10-cluster-state/ibdev2netdev.txt
rdma link show > ~/gb10-cluster-state/rdma-link.txt
show_gids > ~/gb10-cluster-state/show-gids.txt
cp /etc/netplan/41-cx7-static.yaml ~/gb10-cluster-state/41-cx7-static.yaml
```

---

# Known-good results from this setup

After the MikroTik ports were moved to the main hardware-offloaded bridge with PVID 13, switch utilization showed roughly:

```text
qsfp56-dd-1-1   about 193.9 Gbps
qsfp56-dd-1-5   about 193.8-193.9 Gbps
qsfp56-dd-2-1   about 193.9 Gbps
qsfp56-dd-2-5   about 193.8-193.9 Gbps
```

The earlier separate-bridge configuration passed traffic but did not show the `H` flag and was limited to roughly 10G with large retransmit counts. That was the main switch caveat.

---

## 25. Troubleshooting notes

Speed is 2-3GB/s on a single link, 4-6GB/s on dual links. Ensure you followed the Dell setup guide exactly, downloaded the binaries, and upgraded the firmware. 

If `nccl-tests` fails to compile with `mpi.h: No such file or directory`, OpenMPI headers are missing or the build cannot find them. Confirm that `libopenmpi-dev` is installed and that `MPI_HOME` points to `/usr/lib/aarch64-linux-gnu/openmpi`.

If the test binary fails with an undefined NCCL symbol such as `ncclRedOpCreatePreMulSum`, the binary is loading a different NCCL library at runtime than the one it was built against. Re-export `NCCL_HOME` and `LD_LIBRARY_PATH`, forward `LD_LIBRARY_PATH` through `mpirun`, and confirm with `ldd ~/nccl-tests/build/all_reduce_perf | grep -i nccl` on every participating node.

If Open MPI prints warnings about accepting a TCP connection but not finding a corresponding process entry, pin Open MPI control traffic with `oob_tcp_if_include` and `btl_tcp_if_include`. `NCCL_SOCKET_IFNAME` controls NCCL socket behavior; it does not fully control Open MPI's own TCP launch/control path.

If X11 authorization messages appear, keep `env -u DISPLAY -u XAUTHORITY` and `ssh -x` in the launch path. In the working setup these messages were not the root issue, but removing display forwarding keeps the logs cleaner.

If NCCL connects but reports nonzero `#wrong`, stop and debug before collecting bandwidth numbers. A run is only considered valid when all reported rows show `#wrong 0`.
