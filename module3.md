## Module 3

**Recall this difference between SynapseFS and Git**

- SynapseFS uses **`Forward Diffs`:** SynapseFS stores the *oldest* file in full (the Base Model) as a checkpoint and compresses all fine-tuned versions as forward diffs! The reason is that the base model is usually a very standard model, and the community may create fine-tuned versions of that model sequentially which will result in many branches. So forward diffs are optimizing for the ML ecosystem.
- When using SynapseFS, there are **`2 full copies`** of each model. One is the base model stored away as the oldest checkpoint inside `.synapsefs`, and the other is the current model stored in the current `working folder`  which is currently being fine-tuned. All other versions are stored as diffs. If you’re wondering why this doesn’t disobey the “no pre-materialization” rule:
    
    > You are forbidden from reconstructing and saving the entire checkpoint to the disk as a temporary file **upon mounting**.
    > 
    
    The rule only applies to the **mount.** You are not allowed to write anything to the disk *when PyTorch asks you for a tensor*.
    

### What is FUSE?

Before we answer this, it is more helpful to ask a question.

If you just want to access the model you are actively training today, you don't need FUSE. Your active files sit in your normal folder (the "working directory") as full, uncompressed 10GB `.safetensors` files, ready for PyTorch to read.

But what if you want to evaluate a model you committed three weeks ago? Imagine you want to compare the 3 week old model to today’s model? You have two choices:

1. **Without FUSE (`synapse checkout`)**: You tell SynapseFS to extract the old version. It grabs the base model, adds the diffs, and **overwrites** your current active 10GB file with the old 10GB file. This takes tens of seconds and destroys your current workspace. 
2. **With FUSE (`synapse mount`)**: You tell FUSE to mount the old commit to a completely separate, empty folder (e.g., `/mnt/old_model`). FUSE creates a virtual projection. When PyTorch reads `/mnt/old_model/model.safetensors`, FUSE grabs the pieces from the hidden database and stitches them together dynamically in RAM.

Try to understand this: we created an **imaginary folder!** When PyTorch points to that folder and asks for the tensor `layer3.weights` from the 3 week old model, what happens? We HAVE NOT reconstructed the entire 10GB model into `/mnt/old_model` (that is EXACTLY what pre-materialization means)! Instead we do something like this:

- Tell the OS that we have created a FUSE mount in `/mnt/old_model`
- When PyTorch tells the OS that it wants to read `model.safetensors`, the OS doesn’t go read that file (it doesn’t even exist!). Instead, it asks our virtual reader (a program that we have written) for the data. The reader reconstructs THE REQUIRED PART or THE REQUIRED TENSOR of the file from the checkpoint + the diff, applies the reverse permutation to that tensor and hands the bytes back to PyTorch. In short, we *calculate* the bytes that *would’ve been there*  if the file actually existed!

!image.png

About our implementation

- **`fuse_mount.py`** acts as a FUSE "receptionist". It receives OS-level `read()`/`open()`/`stat()` calls from PyTorch and dispatches them to the right reader
- **`virtual_reader.py`** is the brain, it reconstructs *individual tensor byte ranges* on the fly from base + compressed residual, with no temp files ever written to disk. It uses double-checked locking per-tensor for thread safety and an LRU cache to avoid redundant decompression.

### **1. How standard `.safetensors` prevents RAM crashes**

When PyTorch loads a `.safetensors` file, it doesn't actually load the file into RAM. It uses **`mmap`** to map the file to its *virtual* memory address space. To PyTorch, it *looks* like the whole 14GB is available, but nothing is actually in RAM yet. When PyTorch tries to use a specific layer (e.g., to run a matrix multiplication), the Operating System realizes those bytes aren't in RAM yet (a "page fault") and quickly loads *just that specific layer* from the hard drive into RAM.

### **2. How our FUSE Mount handles this**

When you mount a 14GB model through SynapseFS, our FUSE daemon intercepts those "page faults."

Let's say PyTorch tries to access a 50MB tensor in the middle of the model:

1. The OS tells our FUSE daemon: *"PyTorch needs 50MB of data starting at byte offset 5,000,000,000."*
2. Our `VirtualSafetensorsReader` looks at its map and says: *"Ah, byte 5 billion corresponds to `layer.3.weight`."*
3. Our code loads **only the base tensor** for `layer.3.weight` (50MB) and **only the compressed diff** for `layer.3.weight` (maybe 2MB).
4. We decompress it, add them together in RAM, apply the permutation (taking up ~50MB of RAM total), and hand the bytes back to PyTorch.

### **3. The LRU Cache**

To make sure we never exceed the RAM limit, our `VirtualSafetensorsReader` has an **LRU (Least Recently Used) Cache** (you can see it in `virtual_reader.py`). 

The earlier version used to keep the last 8 tensors we reconstructed in RAM. If PyTorch asks for a 9th tensor, we throw away the oldest one to free up RAM. Why is this dangerous?

Now we have implemented a hard storage cap of 256MB.

This means that even if you are mounting and evaluating a massive 14GB model, SynapseFS will only ever use a few hundred megabytes of RAM at any given time!