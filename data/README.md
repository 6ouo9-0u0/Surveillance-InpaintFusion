# data/

Included in this repository (small, no source imagery):

| File | Content |
|---|---|
| `scenes.csv` | all 603 videos: dataset, scene group, variant (pristine / propainter / minimax), frame range, forged-frame range |
| `preprocessing_exceptions.csv` | the 35 CDnet ProPainter videos that were bicubically upscaled to the native resolution |
| `download.md` | where to get the five source datasets (+ IITB-Corridor) |
| `splits/` | explicit scene-group lists for every protocol and seed (LODO adapt/test, pooled 70/15/15, in-domain 70/15/15) |

Verify the splits with `python tools/check_split_overlap.py` (manifests only) and
`python experiments/export_split_manifests.py --check` (against the code).

The derived-data archive (`Surveillance-InpaintFusion-data.zip`, available from the corresponding authors on request) unpacks here and adds:

    data/features/frame_features.csv
    data/predictions/da_onoff_35d/        (stored LODO branch scores)

**Videos and masks are not distributed** (they derive from the source datasets'
imagery and annotations). To retrain the frame-reading branches, regenerate them with
[`../generation/`](../generation/) into `data/videos/<dataset>/<case>.mp4`
(+ `<case>_mask.mp4` for labels).
