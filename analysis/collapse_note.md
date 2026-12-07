Collapse investigation: short note (2 scans, saved masks from Kaggle run)

What we checked
- Re-ran pancreas_186 and pancreas_265 for baseline and every 5, 10, 15, 20. Saved the predicted masks.
- Masks match the per-slice CSV Dice (pancreas_186 intervals exact; other differences are small, mean under 0.03). Likely GPU run-to-run variation.
- For every slice with Dice below 0.2, classified the failure and compared with the every-slice baseline on the same slice.

Failure types (rule: empty = no prediction; wrong place = zero overlap with ground truth; too large/small = predicted area more than 1.5x or less than 1/1.5x of ground truth; otherwise shape/other)

pancreas_186
- Looking at the overlays, in the every-10 run the mask jumps onto a neighboring structure outside the pancreas on slices 14-19 (and partly 20). These slices come from the propagation run from the box at slice 23, not from the box at slice 13 (the runs propagate in both directions from the largest slice, per Zia's correction). The area numbers (predicted 4000-6000 px vs ground truth 700-2300 px) label this "too large", but the real failure is a leak into the wrong tissue.
- No empty masks. The model keeps a mask on the slice, but it's on the wrong tissue.
- The baseline gets 0.44-0.93 Dice on the same slices. The image is segmentable; the problem is how the mask carries forward from the last box.

pancreas_265
- Slices 37-46 are poor even in the baseline (0.05-0.25 on 37-44). The scan is hard, not just the re-prompting.
- Looking at the overlays, the every-10 mask jumps onto neighboring bowel and vessel loops from slice 38 on, and misses the pancreas. The "shape/other" label from the numbers was too vague; it's the same leak pattern as pancreas_186.
- Even the baseline's own box on slice 37 (Dice 0.05) covers several structures at once. The organ is low-contrast and touches bowel, so this scan is hard even with a box on every slice.

What this means
- For pancreas_186, the collapse is caused by propagation from the box at slice 23: the mask drifts and grows instead of tracking the organ as it moves down through slices 14-20.
- For pancreas_265, part of the drop is the scan itself. Re-prompting cannot fully fix that.

Caveats
- Only two scans. Check the same failure pattern across more scans before drawing general conclusions.
- Category thresholds (1.5x size, zero overlap) are my choices.
- Next step: test a fix on these two scans, such as re-prompting when the mask starts growing, or the confidence-threshold method.
