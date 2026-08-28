# Synapse has started…

# PIPELINE for module 1

```jsx
permutational invarinace -> git rebasin
possible issues  - how to deal with resnet like architecture
```

### 1. The alignment engine

**Git re-basin** [https://arxiv.org/pdf/2209.04836](https://arxiv.org/pdf/2209.04836)

This part takes the 2 versions of the model and “re-aligns” the weights of model B to “match” those of model A, such that the diff artifact is easily compressible. This is implemented in the Git re-basin paper.

<aside>
💡

For each layer $l$, it constructs a cost matrix using the (Frobenius) inner product between the reference weights $W^{(A)}_l$ and the target weights $W^{(B)}_l$, conditioned on the previous layer's incoming permutation $P_{l-1}$. It solves the resulting Linear Sum Assignment Problem (LSAP) via the Kuhn-Munkres (Hungarian) algorithm to extract the optimal permutation matrix $P_l$:

$P_l^* = \arg\max_{P_l \in S_d} \langle W_l^{(A)}, P_l W_l^{(B)} P_{l-1}^\top \rangle_F$

The permutation $P$ applied to the output axis of one layer is also applied to the input axis of the next layer. No permutations are applied to the input axis of the input layer and the output axis of the output layer.

</aside>

I tested the hungarian algorithm and another alogrithm ( Sinkhorn cost ) , sinkhorn cost is less accurate but much faster(O(N^2/logN) 

![image.png](Synapse%20has%20started%E2%80%A6/image.png)

Maybe for large cases we can switch to Sinkhorn cost instead of hungarian for time efficiency as it is 7X faster than hungarian
Conclusion-?

```latex
For now we will proceed by using the hungarian algorithm only , if in future 
it becomes a issue due to the time it takes , we can integrate both hungarian
for small cases and sinkhorn for greater N
```

### 2. Computing the diff

Looking into FM-Delta - [https://proceedings.neurips.cc/paper_files/paper/2024/file/7b75a7339dfb256ee4b4bec028a6890b-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2024/file/7b75a7339dfb256ee4b4bec028a6890b-Paper-Conference.pdf)

1. **Delta Compression for** Neural Network Checkpoints

After permutation alignment, we have two checkpoints:

- A: the base/previous checkpoint
- B: the new checkpoint, already reordered to match

Because the models are aligned, their corresponding weights are expected to be numerically close:

                                                                                B≈A

Our objective is to store only the difference between them instead of storing the complete checkpoint B.

Method 1  : Raw XOR data ➖

## Idea

Treat the floating-point values purely as their raw bit representations.

For each corresponding value:

D=Abits⊕Bbits

PIPELINE→

![image.png](Synapse%20has%20started%E2%80%A6/image%201.png)

## Problem

The main problem is that **bitwise similarity does not necessarily correspond to numerical similarity** for floating-point numbers.

For example, crossing an IEEE-754 exponent boundary can cause many bits to change even though the numerical difference is tiny.

Similarly:

+0    and    −0

are numerically equal but have different bit representations.

Therefore, XOR can produce a high-entropy residual even when:

∣A−B∣≪1

**Method - 2 : Ordered-Integer Delta + Sparsity Encoding(BEST METHOD ACCORDING TO ME)**

#### Step 1 — Ordered-integer transformation

x→I(x)x \rightarrow I(x)

where I(x)I(x) is a reversible integer representation of the IEEE-754 bit pattern.

For aligned checkpoints:

A→I(A)

B→I(B)

#### Step 2 — Integer delta

Calculate:

D=I(B)−I(A)

This is performed entirely using integer arithmetic, avoiding floating-point rounding.

Reconstruction is:

I(B)=I(A)+D

followed by the inverse transformation:

B = I^-1((I(B))

Therefore the original FP16/BF16 bit pattern can be recovered exactly.

#### Step 3 — Exploit sparsity

After alignment, many values may have:

D=0D=0

So instead of storing every delta, represent the residual using:

Zero/Non-zero bitmap
+
Non-zero delta values

![image.png](Synapse%20has%20started%E2%80%A6/image%202.png)

The bitmap identifies which positions changed, while only the non-zero deltas need to be encoded.

#### Step 4 — ZigZag encoding

The non-zero signed integers are transformed so that small positive and negative values become small unsigned integers:

0→0

-1→1

1→2

−2→3

2→4

This makes them suitable for compact integer encoding.

#### Step 5 — Varint / entropy coding

The resulting integers can be encoded using:

- Varint
- FSE
- rANS
- Huffman
- Zstd

depending on which gives the best size/speed trade-off.

COMPLETE PIPELINE→

![image.png](Synapse%20has%20started%E2%80%A6/image%203.png)