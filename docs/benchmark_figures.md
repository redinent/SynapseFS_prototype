# Task 4 — Figure explanations, LaTeX-ready

Each section below is written to be pasted straight into a paper. The **Caption**
line is the `\caption{...}` body; the **Body text** is the prose that discusses the
figure; the **Claim** line states precisely which Problem-Statement clause the figure
discharges, which is what a reviewer will check.

`generate_latex_graphs.py` also emits two files you can `\input` directly:

* `figures/figures.tex` — a `figure` environment per plot, in reading order.
* `figures/tab_requirements.tex` — the requirement-coverage table
  (`\label{tab:requirements}`), which is worth placing before the figures so the
  reader knows the figures are not a curated subset.

Preamble assumptions: `graphicx`, `booktabs`, and (for `\Cref`) `cleveref`. The
figures use no LaTeX packages themselves; text is drawn by matplotlib's own maths
renderer, so nothing in the figures depends on your preamble.

Every number quoted below is written as a `\num{}`-free plain figure so it can be
edited; the authoritative values are in the per-figure `.csv` files next to each
plot, and in `results.json`.

---

## Figure 1 — `fig_alignment_quality`

**Caption.**
Alignment quality before and after permutation coordinate descent. Upper panel:
normalised correlation between the base checkpoint and a target whose hidden units
have been relabelled by a known function-preserving permutation, measured with the
same streaming accumulation before and after alignment. Lower panel: fraction of
neuron indices whose recovered correspondence exactly matches the ground-truth
relabelling. The dashed line marks the 0.40 confidence gate below which the system
refuses to emit a diff. Thresholds are enforced on the two architectures the problem
statement puts in mandatory scope (`mlp`, `cnn`); `cnn_seq` and `resnet` are measured
and reported but not scored, for the reasons given in the text.

**Body text.**
Figure~\ref{fig:alignment_quality} isolates the problem the system exists to solve.
The target checkpoints in this figure are *functionally identical* to their bases —
no weight has been changed, only the order in which hidden units are indexed on
disk. Despite computing exactly the same function, they measure as essentially
uncorrelated before alignment: the correlation sits near zero, because correlation
is computed slot-by-slot and every slot has moved. This is the quantitative form of
the observation that motivates the whole system, and it is worth stating as a
measurement rather than as an assertion, because it is the reason a byte-level or
even a tensor-level differ cannot work on checkpoints.

After permutation coordinate descent the mandatory-scope pairs measure at
correlation 1.0000, and the lower panel shows why: the recovered permutation matches
the ground-truth relabelling at every index, in every permutation group, at every
scale, for both the MLP and the plain CNN. Recovery is exact rather than approximate.
Convergence takes two sweeps of coordinate descent — the first fixes every group given
the identity initialisation, and the second confirms that no group changes.

The two optional-scope fixtures fall short, and the figure shows by how much rather
than omitting them. `cnn_seq` loses a small amount of correlation because its
batch-norm modules are named `features.1`, `features.3`, … under `nn.Sequential`
positional naming, which carries no `bn` or `norm` substring for the topology parser's
name heuristic to match; those parameters are therefore left out of every permutation
group and stay mis-ordered. `resnet` loses more, because its `downsample` shortcut
convolutions form the multi-branch topology the problem statement's clarification
explicitly excludes from mandatory fixtures. Both are reported with the reason
attached; \Cref{fig:topology} localises each one to a specific missing axis.

Two details of the measurement matter for its credibility. First, the ground truth
is not derived from the code under test: the fixture generator applies and records
the relabelling independently, and the direction of the correspondence is fixed by
construction (the generator writes `target_row[i] = base_row[gt[i]]`, so a correct
solver must return `argsort(gt)`; a transposed convention would score about `1/n`
rather than something plausible). Second, the correlation *before* is computed by
the same streaming accumulation as the correlation *after*, so the two bars are the
same statistic and their difference is meaningful.

The 0.40 gate is drawn because it is load-bearing in the other direction: it is what
lets the system report that two checkpoints are *not* alignable rather than emitting
a low-confidence match. Note that the gate sits far below the values in this figure —
the margin is what makes it a useful filter rather than a coin flip.

**Claim.** Discharges PS 1.a (recover the correspondence between hidden neurons) and
supplies the "before" measurement that motivates the design. The lower panel is the
permutation-recovery accuracy that Evaluation Metric 1.a scores.

---

## Figure 2 — `fig_compression_ratio`

**Caption.**
Diff-artifact size as a percentage of the target checkpoint, for three kinds of
difference between the two checkpoints: parameter drift with the neuron ordering
left alone, a pure relabelling with the weights left alone, and both together. Bars
are the whole `.syndiff` container including its header, not the payload alone. The
dashed line is the 70\% threshold at which the storage layer stops storing a delta
and re-anchors the file as a full blob.

**Body text.**
Figure~\ref{fig:compression_ratio} is the residual-ratio result, and it is best read
as a comparison between its own bars rather than against an absolute target.

The "relabelling only" bars are near zero. These pairs differ by nothing except
neuron indexing, so once the correspondence is recovered the residual is genuinely
empty and all that remains is the permutation map itself plus the container header.
That is the ideal case, and it establishes that the system's floor is set by
bookkeeping rather than by any inability to cancel the difference.

The result that actually matters is the relationship between the other two bars. The
Problem Statement requires that the artifact "stay small when the models are
semantically close, regardless of how their neurons happen to be indexed on disk" —
which is a statement about *invariance*, not about any particular ratio. So the test
is that adding a relabelling on top of a given amount of drift costs nothing: the
"drift + relabelling" bar sits on top of the "drift only" bar for every fixture. If
alignment were failing, or failing partially, that bar would climb toward 100\% while
its neighbour stayed put. It does not, at any scale, on any of the four architectures —
including the two whose correlation falls short of 1.0, because the residual cost of a
relabelling is governed by how much of the permutation was recovered relative to the
drift already present, not by the absolute correlation.

The absolute height of the drift bars deserves an honest note. These fixtures are
synthetic: the weights are i.i.d. Gaussian and the simulated fine-tuning perturbs
every parameter independently. That is close to a worst case for entropy coding,
because real fine-tuning leaves most parameters nearly untouched and concentrates
change in a few layers, producing a residual with far more structure and far more
mass at zero. The ratios here should therefore be read as an upper bound on what a
real checkpoint pair would cost, and the invariance result — the thing the clause
actually demands — is unaffected by fixture realism either way.

Every bar in this figure corresponds to a reconstruction that was verified
byte-for-byte against the target's SHA-256, including the `.safetensors` header
region; the `byte_exact` column of the accompanying CSV records this per bar.

**Claim.** Discharges PS 1.e (compact artifact, invariant to neuron indexing) and
reports Evaluation Metric 1.c (residual ratio). Byte-exactness (PS 1.f) is verified
for every point plotted.

---

## Figure 3 — `fig_peak_rss`

**Caption.**
Memory cost of out-of-core alignment. Upper: measured peak resident set, against the
in-memory variant and the evaluation hardware budget; "in-memory alignment" is
`align_models_pcd` actually run on the same fixture on the same host, not a model of
it, and "above interpreter baseline" subtracts the cost of a bare Python process with
PyTorch imported, measured the same way. Lower: the working set each variant
*structurally* requires — the in-memory variant both checkpoints plus the working copy
it mutates, the streaming variant one float32 tensor pair plus one permutation group's
similarity matrix. Both panels log scale.

**Body text.**
Figure~\ref{fig:peak_rss} addresses the constraint that disqualifies solutions
outright: Evaluation Metric 1.a.ii caps the evaluation hardware at 16\,GB of system
RAM and 8\,GB of VRAM, and states that a system which runs out of memory at fixture
size fails the metric regardless of how good its other numbers are.

The comparison bar is not a strawman, and it is not an estimate either. The obvious
implementation of permutation coordinate descent — the one this codebase also ships, as
`align_models_pcd` — holds both checkpoints as state dictionaries and mutates a working
copy of one of them as it composes permutations. The harness runs it, on the same
fixture, in the same kind of isolated subprocess, and plots its measured peak. Where it
would not fit in available memory the harness records that refusal explicitly, which is
itself the result: at the 7B fp16 scale the Problem Statement names, three resident
copies is roughly 42\,GB, about 2.6 times the entire budget. The streaming path
(`align_models_pcd_streaming`) instead memory-maps both files and pulls one tensor pair
at a time, releasing each tensor's pages once it has been copied out.

Three methodological points change how these numbers should be read.

First, the peak is the operating system's own high-water mark — `PeakWorkingSetSize` on
Windows, `VmHWM` on Linux — read by the measured process immediately before it exits,
not a sampled maximum. A sampling loop can miss a transient allocation entirely, and
peak memory is precisely the quantity where a missed spike is the interesting event.

Second, each measurement runs in a freshly spawned interpreter whose only job is that
one operation, so nothing the harness is holding contributes. The interpreter baseline
is measured identically and reported separately rather than folded in, because a
several-hundred-megabyte PyTorch import is a fact about PyTorch and would otherwise
swamp the signal at small scales.

Third — and this is why the figure has a second panel — mapped-page accounting is
platform-dependent, and that is what the lower panel exists to route around.
`LazySafetensorsReader` releases each tensor's pages with `madvise(MADV_DONTNEED)` after
copying them out, but `mmap.madvise` is Unix-only. Where it is unavailable, clean mapped
file pages stay in the process working set and resident-set size tracks *file* size for
reasons that have nothing to do with how the algorithm is written.

It is tempting to assume that comparing two RSS figures cancels this, since both variants
are affected. It does not — they are affected by different amounts, and on the host these
numbers were taken the measured comparison lands at 0.90–0.99×, apparently showing the
streaming path costing slightly *more*. Reading that as evidence about the algorithm would
be wrong. (Private commit charge is no better: PyTorch's reservations make it larger than
RSS.)

The lower panel therefore states the comparison as arithmetic over the algorithm, which no
operating system can distort. The streaming path holds one tensor pair upconverted to
float32 plus one group's $N \times N$ similarity matrix; the in-memory variant holds three
copies of the checkpoint. Crucially both of the streaming terms are set by the *widest
layer*, not by the parameter count — and a 7B model's widest layer is a few thousand units,
the same order as the fixtures here. That is why the projection to 7B in the results is a
real extrapolation rather than a linear guess, and why the in-memory variant's 42 GB
requirement at that scale is disqualifying while the streaming path's is not.

The one thing the lower panel does *not* show is a uniform win, and that is correct rather
than a defect: at the smallest fixture the widest group is the 1000-way classifier, so a
4 MiB similarity matrix sits against a 0.4 MiB checkpoint. The claim being tested is that
the bound does not grow with total parameter count, so what the suite enforces is the
trend across scales — the bound falling as a fraction of the checkpoint — together with the
comparison at the largest scale. A whole-checkpoint implementation would sit flat at 3.0
and fail both.

**Claim.** Discharges Evaluation Metric 1.a.ii (completes within 16\,GB RAM / 8\,GB
VRAM without OOM) and supports 1.a.iii (streaming rather than whole-checkpoint
loading).

---

## Figure 4 — `fig_ablation`

**Caption.**
Contribution of each mechanism, measured by removing it. All four encodings are
applied to the same tensor pairs in the same process, so the only variable is the
encoding. Left to right: the target stored outright under lzma with no delta at all;
a byte-wise XOR delta compressed with lzma, which is what a binary differ sees; the
FM-Delta ordered-integer residual with the recovered permutation *not* applied; and
the shipped path, FM-Delta plus alignment plus the FM++ range coder.

**Body text.**
Figure~\ref{fig:ablation} is the "why is it built this way" figure, and it is
organised around the two obstacles the problem statement names in its introduction.

The first obstacle is IEEE-754 representation. A numerically tiny change to a weight
can flip its exponent field and its sign bit, so the byte-level difference between
two near-identical checkpoints is high-entropy even though the *numerical*
difference is small. The gap between the second and fourth bars is the cost of that
effect: mapping both operands to monotonically-ordered integers before subtracting
turns small weight perturbations into small integers clustered at zero, which an
entropy coder can actually exploit. The first bar is the reference point — what
Git~LFS or S3 effectively achieve, given the benefit of generic compression — and it
is the number every other column has to beat in order to justify existing.

The second obstacle is permutation invariance, and it is the difference between the
third and fourth bars. Both use identical FM-Delta mapping and the identical entropy
coder over the identical tensors; the only difference is whether the recovered
permutation is applied first. The third bar is therefore not a hypothetical
alternative system but a faithful measurement of *this* system with Module 1 deleted,
and it sits close to the no-delta baseline: without alignment, delta compression of
permuted checkpoints buys almost nothing, because subtracting mismatched neurons
produces noise. This is the single most important number in the evaluation, because
it is the only one that demonstrates the alignment engine is doing load-bearing work
rather than decorating a compression pipeline.

Note that the ordering of the middle two bars is fixture-dependent and not
meaningful in itself: a byte-XOR delta of *aligned* tensors already benefits from
alignment, so it is not a pure baseline. The two comparisons that are controlled are
bar 2 versus bar 4 (representation) and bar 3 versus bar 4 (permutation), and those
are the ones the text above draws on.

**Claim.** Quantifies the two problems the Problem Statement introduction names, and
supports Evaluation Metric 5.a.ii, which asks teams to justify the chosen
compression scheme against alternatives.

---

## Figure 5 — `fig_codec`

**Caption.**
Residual ratio (upper) and encode/decode throughput (lower, log scale) for every
codec the system can dispatch, over an identical set of aligned residuals with
identical FM-Delta preprocessing. The shipped default is highlighted. Round-trip
exactness was asserted per codec; the `lossless` column of the accompanying CSV
records it.

**Body text.**
Evaluation Metric 5.a.ii asks for the compression scheme to be justified against
alternatives rather than merely described, so Figure~\ref{fig:codec} runs the
alternatives. All of them operate on the same aligned residuals, so the comparison
isolates the entropy coder.

The chunk-parallel FM++ range coder (`fmpp`) gives the best ratio, but the ratio
spread across the credible candidates is modest — the byte-grouped range-coder
variants and even stock lzma land within a few percentage points. The stronger
argument for the choice is in the lower panel: the range-coder family decodes an
order of magnitude faster than lzma, and decode throughput is the metric that
matters operationally. Encoding is paid once, when a checkpoint is committed;
decoding is paid on every checkout and on every page fault through the virtual
mount, so it sits directly under the latency the mount is graded on
(Evaluation Metric 2.b). A codec that wins on ratio and loses badly on decode would
be the wrong trade for this system, and this figure is what makes that trade
explicit rather than asserted.

The `lossless` assertion is not a formality. Byte-for-byte reconstruction (PS 1.f)
is a hard requirement, so a codec that loses a single bit is disqualified whatever
its ratio; reporting a ratio without that flag beside it would be reporting a
meaningless number. Codecs shown as unavailable are recorded rather than omitted, so
the table cannot be read as a curated selection.

**Claim.** Supports Evaluation Metric 5.a.ii (justify the compression scheme against
alternatives) and, via the decode panel, the cost model behind Evaluation
Metric 2.b.

---

## Figure 6 — `fig_scaling`

**Caption.**
Alignment wall-clock time (upper) and peak resident set above the interpreter
baseline (lower) against checkpoint size, both log-log. The dashed reference in the
lower panel is $y=x$: the locus a system that loads whole checkpoints into memory
would follow.

**Body text.**
Figure~\ref{fig:scaling} is the scaling evidence for PS 1.i, which requires the
Module~1 guarantees to hold "across checkpoints of meaningfully different scale" and
asks specifically that robustness be demonstrated on both a small and a large model
of the same family rather than on one size the system happened to be tuned for.

The lower panel is the load-bearing one. A system that loads both checkpoints into
memory has peak memory proportional to file size and would track the dashed $y=x$
line. The measured points sit far below it and rise far more slowly: the harness
fits a least-squares slope of resident-set growth against checkpoint size across
every scale in the sweep, and enforces that it stays below 1.0. That slope is the
scale-free version of the claim, and it is what licenses extrapolating to the 7B
fixtures the automated evaluation uses — memory is bounded by the working set (the
largest single tensor, plus one $n \times n$ similarity matrix for the group
currently being solved), not by the checkpoint.

The upper panel is close to linear in checkpoint size over this range, which is the
expected behaviour: each coordinate-descent sweep touches every tensor once, and the
number of sweeps is data-dependent rather than size-dependent — two, in every case
measured here. The per-gigabyte figure derived from this panel is what the
`results.json` verdict is taken against, but note that the smallest fixtures are
excluded from that verdict: at well under a megabyte the fixed costs (assignment
solves, header parsing, interpreter startup) dominate completely, and normalising
them per gigabyte produces a number that describes overhead rather than throughput.
The harness reports those points and says explicitly that it is not enforcing
against them, rather than quietly including them in a favourable direction or
excluding them silently.

**Claim.** Discharges PS 1.i (guarantees hold across scale) and is the primary
evidence for Evaluation Metric 1.a.iii (out-of-core streaming rather than
whole-checkpoint loading). The upper panel reports Evaluation Metric 1.b.

---

## Figure 7 — `fig_mount`

**Caption.**
Virtual-mount read performance. Left: sequential read throughput at three request
sizes, with the page cache dropped and warm. Right: latency percentiles for 4\,KiB
random reads, separated into first touch of a tensor — which pays a full decompress —
and subsequent reads served from the reader's LRU. Log scale on the right panel.

**Body text.**
Figure~\ref{fig:mount} reports Evaluation Metric 2.b, and the split in the right
panel is the more informative half.

The mount reconstructs whole tensors, not byte ranges: a read that touches any part
of a tensor causes that tensor's residual to be decompressed, its permutation
inverted, and the result cached under a 256\,MB LRU. So the cost of a read depends
almost entirely on whether it is the first to touch its tensor. The first-touch tail
is what a cold sequential scan pays; the cached distribution is what a loader
walking a tensor it has already entered pays, and it is orders of magnitude cheaper.
Reporting a single blended average would hide exactly this structure, and with it the
reason the mount is viable: real loaders read tensors, not scattered pages, so the
amortised cost per tensor is paid once.

The throughput panel shows the expected sensitivity to request size — larger requests
amortise the per-call range lookup and the Python call overhead. The reader indexes
its tensor ranges with a sorted start-offset array and a binary search rather than
scanning every range per request, which is what keeps the 4\,KiB column (the size the
kernel actually issues through FUSE by default) from collapsing as tensor count
grows.

One caveat is stated on the figure itself rather than buried: the cold-cache bars are
labelled with *how* the cache was dropped. On Linux this is `posix_fadvise` with
`POSIX_FADV_DONTNEED`, which reliably drops the file's clean pages, and the label
reads "cold page cache". On other platforms eviction is best-effort and the API
reports nothing about whether the purge occurred, so the label says "best effort" and
the cold/warm gap should be read as a lower bound on the true cold penalty. The
Problem Statement specifies cold-cache benchmarking (clause 3.e) and it would be
straightforwardly dishonest to print a number labelled "cold" that might not be.

**Claim.** Reports Evaluation Metric 2.b (mmap/read throughput and latency under
dynamic reconstruction). The cold-cache labelling addresses the benchmarking
condition in PS 3.e.

---

## Figure 8 — `fig_storage`

**Caption.**
Upper: cumulative bytes stored for a history of successive fine-tuned revisions of
one checkpoint, for SynapseFS against one full copy per version — the behaviour of
Git~LFS, the Hugging~Face Hub, or S3. Lower: wall-clock time to physically
reconstruct each revision onto disk; diamonds mark revisions stored as full blobs
(anchors) rather than deltas.

**Body text.**
The upper panel of Figure~\ref{fig:storage} is the end-user-visible payoff, and it is
the claim the problem statement opens with: existing tools "store full or near-full
copies of each version". The gap between the two lines widens with every revision,
because each additional version costs a residual rather than a checkpoint.

The lower panel answers a question the storage design raises. Deltas are stored
against an *anchor* commit that holds the file as a full blob, never against the
immediate parent, and `_checkout_file` recurses down the `base_commit` chain to
rebuild whatever it needs. A naive forward-diff chain would therefore make
reconstruction cost grow linearly with history depth — revision $k$ would require $k$
reconstructions — and that would be a serious defect at realistic history lengths.

The measured curve does rise, and it is worth being precise about why, because the
raw shape alone does not settle the question. Reconstruction cost has two terms:
the number of hops down the chain, and the size of the residual being decoded at each
hop. In this history each revision drifts a little further from its anchor, so the
stored residual itself grows with depth, and a rising curve is consistent with both
"walking a longer chain" and "decoding a bigger delta". The harness separates them
two ways. It normalises time by stored delta bytes — flat under one-hop
reconstruction, rising under chain-walking — and independently it counts hops
structurally, by walking `TreeEntry.base_commit` back to the first full blob with no
timing involved. That count is 1 at every depth. The rise in the figure is residual
growth, which is inherent to storing a delta, and not chain traversal, which would
have been a design flaw.

**Claim.** Discharges PS 2.e (any previously stored version reconstructs exactly —
verified by SHA-256 for every point plotted) and supplies the physical checkout-speed
measurement. The storage comparison quantifies the motivation in the problem
statement's introduction.

---

## Figure 9 — `fig_sync`

**Caption.**
Bytes (upper) and content-addressed objects (lower) transferred at each stage of peer
synchronisation: an initial clone into an empty peer, the same fetch repeated
immediately, a fetch after the source gained one new delta revision, and a fetch
resumed after being interrupted partway.

**Body text.**
Figure~\ref{fig:sync} is deliberately a figure about *what does not move*.

The second group is the sharpest single test in Module~4. Repeating a completed fetch
must transfer exactly zero objects and zero bytes, and it does. That is only possible
if the peer diff is computed over content addresses — the client walks the remote
manifest, takes a set difference against its local object store, and requests the
remainder — rather than over timestamps, sizes, or file names. The problem statement
requires this diffing to be implemented by the team rather than delegated to `rsync`
or `rclone` (clause 4.c), which the suite verifies structurally alongside this
measurement.

The third group is the differential-transfer result that Evaluation Metric 4.b
grades. After the source repository gains one new revision, the receiving peer pulls
only the new commit, its tree, and the new `.syndiff` — a small fraction of a
checkpoint. Critically, the anchor blob the delta is taken against does *not* move
again: the receiving peer already holds it, content addressing tells both sides so,
and the transfer skips it.

The fourth group covers clause 4.b, and the property being demonstrated is subtler
than throughput. A fetch is interrupted after a known number of objects have landed.
The branch reference on the receiving side must not have moved — `fetch` advances it
only after every object is present and each one has been verified against the hash it
was requested under — so the interrupted peer is left holding staged objects and an
unchanged ref, which is a recoverable state rather than a partially-applied one.
Resuming then re-requests nothing already received, and the resumed peer verifies
cleanly. The interruption point is forced deterministically at an object boundary
rather than by killing the process at a wall-clock offset, so "how much was already
received" is a known quantity and "nothing was re-transferred" is a checkable claim
rather than an approximate one.

**Claim.** Discharges PS 4.a (transfer only the blocks the peer lacks) and PS 4.b
(interrupted sync is recoverable and resumes without re-transfer), and reports
Evaluation Metric 4.b.

---

## Figure 10 — `fig_hungarian`

**Caption.**
Wall-clock cost of a single Jonker--Volgenant linear-assignment solve against
permutation-group size, on the dense similarity matrices alignment produces. Log-log,
with an $O(n^{3})$ reference through the first point.

**Body text.**
Alignment wall-clock time (Evaluation Metric 1.b) is the sum of two terms with
different asymptotics, and Figure~\ref{fig:hungarian} separates them. Accumulating a
group's similarity matrix is $O(n^{2}d)$ in the layer width $n$ and the summed
feature dimension $d$; solving the resulting assignment problem is $O(n^{3})$ in the
width alone. Reporting only the total leaves it unknowable which term will dominate
at the top of the evaluation range, which is exactly the question someone sizing this
for a 7B model needs answered.

The measured curve tracks the cubic reference closely, confirming that the solver is
the term that will eventually dominate — but the constant is small, and the sizes
that matter are layer widths rather than parameter counts. A permutation group is one
layer's hidden units, so even a very large model has groups in the low thousands, and
the figure shows those solving in tens of milliseconds. This is the reason the design
decomposes the problem into one assignment problem per group and cycles (permutation
coordinate descent over a sum of bilinear assignment problems) rather than attempting
a joint optimisation: the joint problem is quadratic assignment and intractable,
whereas $L$ independent cubic solves over widths in the thousands are cheap and, in
practice here, converge in two sweeps.

**Claim.** Supports Evaluation Metric 1.b by identifying which term governs alignment
cost at scale, and justifies the coordinate-descent decomposition — one of the
architectural trade-offs Evaluation Metric 5.a.ii asks to see defended.

---

## Figure 11 — `fig_concurrency`

**Caption.**
Aggregate read throughput through the virtual mount against the number of concurrent
reader threads, with the correctness outcome annotated on each bar. All threads
issue randomised, deliberately overlapping reads against a cold reader, and every
returned byte range is compared against the original checkpoint file.

**Body text.**
Figure~\ref{fig:concurrency} covers PS 3.f, which requires that multiple concurrent
readers all get correct data with no crashes and no corruption from data races, and
which Evaluation Metric 2.a scores explicitly.

The design of the test matters more than the throughput number. Threads start behind
a barrier and read randomised overlapping ranges from a reader whose cache is empty,
which maximises the chance that two threads demand the same not-yet-reconstructed
tensor simultaneously — the window in which a missing lock would actually manifest.
The reader guards this with double-checked per-tensor locking: a fast path under the
cache lock, then a per-tensor lock, then a re-check. Notably the per-tensor lock
deliberately outlives its cache entry; removing it on eviction would hand a
*different* lock object to the next reader of that tensor, letting two threads
decompress it at once, which is wasted work under precisely the concurrent cold-cache
read being graded.

Crucially, every byte returned by every thread is compared against the original file
rather than merely checked for absence of exceptions. A data race in a reconstruction
path does not usually crash; it returns plausible-looking wrong bytes. A test that
only asserted "no exception raised" would pass on a badly broken implementation, so
the annotation on each bar reports byte-level correctness, and that is the result
being claimed.

**Claim.** Discharges PS 3.f (concurrent readers, no crashes, no corruption) and
supports Evaluation Metric 2.a.

---

## Figure 12 — `fig_topology`

**Caption.**
Alignment quality by the source the permutation grouping was derived from. Upper
panel: post-alignment correlation for each architecture under a complete
`config.json`, under the name-and-shape heuristic with the config suppressed, and
under a `config.json` from which the `flatten` node has been omitted. Lower panel:
the number of *blocked* axis links each source recovers — the `conv → flatten →
linear` boundaries where one channel owns a contiguous run of classifier columns.
The dashed line is the confidence gate below which the system refuses to emit a diff.

**Body text.**
Figure~\ref{fig:topology} isolates the layer that everything else in Module~1 depends
on. Alignment can only be as correct as the grouping it is handed, and that grouping
comes from a heuristic over tensor names, optionally overridden by a `config.json`.
Neither source raises on being wrong: a dropped axis produces a permutation that looks
perfectly plausible and reconstructs the wrong tensor. So the grouping is measured
directly rather than trusted.

Three results are worth drawing out.

First, the complete-config and heuristic bars are identical for every architecture, and
the harness checks this on *axis sets* rather than on group identifiers and sizes. That
distinction is not pedantry. At a flatten boundary the two derivations produce the same
group identifiers with the same sizes while one of them has silently dropped the blocked
link — so an identifier-and-size comparison would report agreement on precisely the
disagreement that matters. Agreement matters because the artifact stores whichever
grouping was used: if the two sources could diverge, an encode performed with a config
present and a decode performed without one would permute differently, and the
byte-exactness guarantee would depend on a file being where it was last time.

Second, the lower panel shows the blocked links being found. A convolutional stack ending
in `flatten → linear` is the case most likely to be handled wrongly, because permuting
one output channel means moving a whole contiguous run of classifier columns rather than
a single column. The parser recovers the block factor from both sources, and the upper
panel confirms the consequence: correlation 1.0000 on the plain CNN.

Third, the third bar is a deliberate failure and the interesting result is *how* the
system fails. `_config_link_plan` blocks a classifier's input axis only when the config
declares the flatten, so a config missing that one node leaves the two layer widths
irreconcilable and the link is dropped. That single omission takes post-alignment
correlation from 1.0000 to 0.118. The point is not that alignment breaks — it obviously
must — but that the resulting correlation lands far below the 0.40 confidence gate, so
`create_diff_artifact` raises `UnalignableCheckpointsError` and the storage layer falls
back to a full blob. A grouping defect that is *caught* costs the user disk space; one
that is accepted costs them a silently corrupt checkpoint. This figure is the evidence
that this class of defect lands in the first category.

The unenforced architectures are visible here too, and this is the figure that locates
the edge of the parser's coverage: `cnn_seq` uses `nn.Sequential` positional naming, so
its batch-norm module is called `features.1` and carries no `bn` or `norm` substring for
the name heuristic to match; its normalisation parameters are consequently left out of
every group, which costs a small but real amount of correlation. `resnet` carries
`downsample` shortcut convolutions, the multi-branch case the problem statement's
clarification explicitly declares optional. Both are reported rather than scored, with
the reason attached, because a sweep containing only cases that pass would say nothing
about where the system's limits actually are.

**Claim.** Discharges PS 1.b (topology parsed from `config.json`, with a sane fallback)
and PS 1.c (the correspondence reaches normalisation parameters and blocked flatten
axes). The third bar contributes to PS 1.h: a topology defect must be reported, not
silently absorbed.

---

## Suggested figure ordering in the paper

The figures tell a single argument in this order, and `figures/figures.tex` emits
them in it:

1. **The problem is real** — `fig_alignment_quality` (upper panel): functionally
   identical checkpoints measure as uncorrelated.
2. **Each mechanism is necessary** — `fig_ablation`: remove alignment, remove
   FM-Delta, watch the residual collapse back toward a full copy.
3. **The result** — `fig_compression_ratio`: and it is invariant to indexing.
4. **It rests on a grouping that was checked, not assumed** — `fig_topology`.
5. **It fits the hardware** — `fig_peak_rss`, `fig_scaling`.
6. **The choices were compared, not assumed** — `fig_codec`, `fig_hungarian`.
7. **The system around it works** — `fig_storage`, `fig_mount`, `fig_concurrency`,
   `fig_sync`.

Place `tab_requirements.tex` before figure~1: it lists every measurable clause of the
problem statement with its verdict, which frames the figures as a selection *from* a
complete audit rather than as the whole of it.
