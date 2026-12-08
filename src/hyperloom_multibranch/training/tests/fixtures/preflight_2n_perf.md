# Nodes
| Node | Hostname |
|------|----------|
| 0 | ml-ai-ubuntu-gpu-mi325x8-2048gb-fabric-4 |
| 1 | ml-ai-ubuntu-gpu-mi325x8-2048gb-fabric-5 |
# InterNode Comm
## InterNode - allreduce
=======InterNodeComm - allreduce-2nodes (us)=======
| Leader hostname | Node | Rank | 64MB | 1024MB|
|----------|----------|----------|----------|----------|
| ml-ai-ubuntu-gpu-mi325x8-2048gb-fabric-4 | 0-1 | 0-15 | 626.35 | 5675.52|
=======InterNodeComm - allreduce-2nodes (GB/s)=======
| Leader hostname | Node | Rank | 64MB | 1024MB|
|----------|----------|----------|----------|----------|
| ml-ai-ubuntu-gpu-mi325x8-2048gb-fabric-4 | 0-1 | 0-15 | 200.89 | 354.73|
## InterNode - alltoall
=======InterNodeComm - alltoall-2nodes (us)=======
| Leader hostname | Node | Rank | 64MB | 1024MB|
|----------|----------|----------|----------|----------|
| ml-ai-ubuntu-gpu-mi325x8-2048gb-fabric-4 | 0-1 | 0-15 | 795.66 | 11099.20|
=======InterNodeComm - alltoall-2nodes (GB/s)=======
| Leader hostname | Node | Rank | 64MB | 1024MB|
|----------|----------|----------|----------|----------|
| ml-ai-ubuntu-gpu-mi325x8-2048gb-fabric-4 | 0-1 | 0-15 | 79.07  | 90.69 |
