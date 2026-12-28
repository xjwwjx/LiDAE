# Four-detector comparison (Table II)

[Summary](table2.csv) · [Accuracy by seed](accuracy.csv) · [Timing by seed](timing.csv)

Run from the repository root with Python 3.9+ (standard library only):

```bash
python benchmarks/12-04-v1/verify.py
```

The verifier rebuilds the 12 summary rows from 72 accuracy measurements and
24 timing records. This checks aggregation without requiring GPUs or images.

- Training used synthetic HazyDet fog, 12 epochs and seeds 0, 1 and 2. All four
  LiDAE variants start from the same [12-04-v1 front end](../../liia_1204/)
  before detection-specific adaptation. The VFNet baseline uses three classes.
- FCOS uses centerness for both rows. LiDAE uses contrast off for both accuracy
  and timing. The three real-fog datasets informed that inference choice.
- Accuracy is reported in percent. We average datasets within each seed, then
  report mean ± sample standard deviation. Gains are paired differences in
  percentage points, computed before rounding.
- FPS pools 200 timed frames per seed on an RTX 4090 D, batch one, padded
  input 1344 × 800. It is total frames divided by total elapsed seconds.
  Timing includes preprocessing through prediction transfer to CPU, excluding
  image decoding. SHA256 identifies the checkpoint for each timing run.
- GFLOPs count a multiply-add as two operations. The three-class VFNet baseline
  cost was derived from the earlier 80-class profile by subtracting the removed
  classification outputs: 455.254904832 − 2 × 22323 × 77 × 256 × 9 / 1e9
  = 447.334347264 GFLOPs. FPS was measured directly.
