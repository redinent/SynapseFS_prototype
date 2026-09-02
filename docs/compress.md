# SynapseFS Diff Compression & Decompression Framework

This document outlines the architecture and execution flow of SynapseFS's diffing engine, detailing how neural network checkpoints are efficiently compressed, stored, and reconstructed either physically on disk or virtually in RAM.

---

## 1. The `.syndiff` File Structure
A `.syndiff` file is a self-contained, highly compact artifact that stores the difference between a base checkpoint and a target checkpoint. It is structured sequentially:

1. **Magic Header (8 bytes):** The string `SYNDIFF\x01` identifies the file format.
2. **Metadata Length (8 bytes):** An unsigned 64-bit integer specifying the length of the JSON header.
3. **JSON Metadata:** Contains:
   - The original `target_header_raw` (to fake/reconstruct the final `.safetensors` file).
   - The `permutations` dictionary (rules to mathematically un-shuffle the aligned tensors).
   - The `tensor_entries` list, detailing the compressed byte-length (`comp_len`) of each tensor's payload.
4. **Compressed Payloads:** The FM++ compressed binary data for each tensor, packed sequentially one after another.

---

## 2. Compression Flow (`create_diff_artifact`)
Compression occurs **per-tensor** to maintain an O(1) memory footprint during the commit process:

1. **Streaming Load:** The engine streams one tensor at a time from both the base and target checkpoints.
2. **Alignment:** The target tensor's rows/columns are permuted (shuffled) to maximally align mathematically with the base tensor.
3. **Residual Calculation & Compression:** The difference (residual) between the base and the aligned target tensor is calculated. This residual is passed to the FM++ Range Coder, which outputs a single, compressed block of bytes.
4. **Sequential Append:** The compressed block is immediately appended to the `.syndiff` payload region. Because tensors are processed sequentially, their payloads are never globally jumbled.

---

## 3. Virtual Decompression (FUSE Mount)
When a user mounts a checkpoint via `synapse mount`, SynapseFS uses a "zero-prematerialization" strategy. It tricks the OS into seeing the full `.safetensors` file, but only reconstructs data on-the-fly in RAM as it is actively read.

### Memory Mapping and Zero-Copy Pointers (`fuse_mount.py`)
- The mount parses the `.syndiff` JSON metadata to find the lengths of each tensor's payload.
- It steps through the sequential payload data, slicing a lightweight `memoryview` pointer for each tensor. These pointers describe the exact RAM addresses where a tensor's compressed bytes live, entirely avoiding copying the payloads into memory.

### On-Demand Reading (`virtual_reader.py`)
When the OS issues a read request (e.g., "Give me 4KB at offset 8192"):
1. **O(log N) Lookup:** The `VirtualSafetensorsReader` uses a pre-calculated interval index and binary search (`bisect`) to instantly identify which tensor(s) overlap with the requested byte range.
2. **Double-Checked Locking:** To ensure thread safety in the FUSE daemon, a per-tensor lock and double-checked caching mechanism ensure that multiple threads do not wastefully decompress the same tensor simultaneously.
3. **Decompression & Un-Shuffling:** The base tensor is fetched and mathematically merged with the compressed payload (`memoryview`) via `decompress_residual`. The resulting tensor is then mathematically un-shuffled using the inverted permutation rules from the metadata.
4. **LRU Caching:** The resulting raw bytes are cached in an LRU (Least Recently Used) cache (default 256MB) so subsequent reads to the same tensor are instantaneous. The requested 4KB slice is then returned to the OS.

---

## 4. Physical Decompression (Checkout)
When a user physically restores a repository state via `synapse checkout`, the system physically rebuilds the checkpoint on the hard drive.
- Triggered via `apply_diff_artifact`, the engine streams the base `.safetensors` file and the `.syndiff` file.
- It iterates through the tensors sequentially, decompresses their residuals, un-shuffles them, and writes the rebuilt bytes directly to a brand new `.safetensors` file on disk.
