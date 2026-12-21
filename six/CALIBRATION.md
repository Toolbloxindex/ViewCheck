# Additional classical comparator

Recorded during six-view development after the first classical sweep and before running the new correction. The earlier metrics remain available. On B02 the sum of calibrated void measurements was only 58.4% of the forward-projected FBP segmentation. On B05 it was 74.3%. The median signed deviation for B02 on occupied rays was about −0.046. The full view count cannot repair a systematic calibration error by itself.

An empty part of the outer ring provides a proxy for changes of the solid response. Compute source-centered chord lengths from the selected rows, use only lengths between 175 and 240 in high-resolution pixels, and divide the original measurement by the median ratio to the blank's interpolated response. Clip this divisor into [0.93, 1.08] for all scans. Use the same geometry model and detector pooling. Several effects including support radius, attenuation and detector drift can contribute. A unit here is a normalized radiographic line integral.

This step assumes that over half the chosen samples miss every internal void. It may fail near a hole that opens to the surface or on a noncircular part. Never give the scan gain or hidden model error from the full scan to the learned algorithm.

Replay the full classical sweep after the correction, and compare the learned method against the stronger of newly calibrated and original classical rules by mean B score. For each budget this is one rule applied to all parts. All B estimates are exploratory. Save new predictions before scoring. The B prior and calibration will require a new blind check.
