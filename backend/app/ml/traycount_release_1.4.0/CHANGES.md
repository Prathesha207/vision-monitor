# TrayCount changes

## 1.4.0 (2026-11-30)
New model, six rule fixes, 1.4 - 1.75x faster. Package = our runtime: counts, pauses and IDs identical frame by frame
(b4be, 12-45, Farhan_1790, 1499 frames compared, final settings).
- Model `weights/best_seg_v5_ft.pt` (v5: v4 trained 20 more epochs on our corrected labels + hand outlines + extra frames
  of touching same-coloured toys). Held-out test frames, mask mAP50-95: ducks 0.946, non-ducks 0.901, tray 0.992. It also
  outlines hands (class `hand`, never counted as a toy; not used for the pause yet - the person model still is).
- Measured on our 16 labelled videos (labels corrected this week; model outputs compared frame by frame with them):
  counts right on 100 % of frames in 15 videos; IDs 98.9 - 100 % in 15 videos. The 16th (Farhan_2026: every toy taken off,
  then thrown back one by one): counts 98.8 %, IDs 89.7 %.
- Speed (`runtime.speed`, all on): FP16 toy model, the arm check's person model at 640 px with small masks, MediaPipe hands
  running while the GPU models run, toy masks cut out on the GPU (same result). NVIDIA DGX Spark (GB10), whole videos,
  process_frame only (speed settings off, first 30 s: 12-45 7.2 fps, b4be 10.3, Farhan_1790 13.7): 14-41 14.8 fps, duck_new_video3 10.3 (slowest
  second 9.6), 12-45 12.6, b4be 14.3, Farhan_1790 22.8; with our overlay video written too 9.0 - 20.3. Counts identical on
  all 16 videos with and without them; pauses may end up to 0.3 s later. `runtime.fast_masks` (half-size masks, +10 % speed)
  stays OFF: it made touching toys' edges coarser (heads / beaks in the neighbour's mask 11 % more often).
- Fix: toys on an empty part of a white tray were dropped as "off the tray" (`runtime.tray_clean.toys_on_raw: true`: which
  toys are on the tray is decided on the model's own tray outline; the hand check keeps the cleaned one). 14-41 frames
  checked: 19 -> all 20 toys kept.
- Fix: a 2 s false pause from MediaPipe seeing a "hand" for 3 frames with no arm (`runtime.hand.mp_alone_min_frames` 3 -> 5).
  16 videos: 3 pauses removed, all checked by eye as false, no new pause.
- New `runtime.id_recheck`: IDs given by look only after a hand are checked again 4 s later with the views since; two toys of
  one kind that fit clearly better swapped get their IDs back. Fired twice in 16 videos, both right (14-41 pink pug / cow
  duck, e192): IDs 96.6 -> 99.0 % and 98.1 -> 98.9 %.
- New `runtime.return_rematch`: toys put back while others are still missing are matched to the missing IDs together (one
  best pairing, re-done every second) instead of one by one as each lands. Farhan_2026: 8 -> 16 of 18 ducks end with their own ID.
- New `runtime.back_quick`: a toy put back that clearly looks like a missing one is counted after 0.3 s instead of 1 s.
- New `runtime.part_split`: the model sometimes gives ONE mask over two touching toys with a higher score AND each toy's own
  mask with a lower score; the separate masks are now used (b4be: the two black ducks, f301-315). Acted on 39 of 36,865
  frames in 16 videos; counts and pauses identical with and without.
- `id_events`: also `swapped` from `id_recheck`, and new type `rematched` (`ids` = the IDs that moved to another toy).
Known (not fixed): two look-alike toys seen from other sides after a hand can swap IDs (Farhan_2026: two yellow ducks);
two black ducks thrown back can keep each other's IDs; a toy thrown in is counted 0.1 - 0.5 s after it lands. Masks (model):
on 17 of 9,543 labelled frames one mask still covered two touching toys (both >= half covered), and on more frames a
head / beak / face sits in the touching neighbour's mask (e.g. a duck's yellow face next to a yellow duck); counts and IDs
were not affected there.
- Two models ship (please test both, see README "Two models"): `config.yaml` = v5, `config_v5b.yaml` = v5b (v5 trained 15 more
  epochs on the frames where v5 merged / crossed masks): fewer masks over two whole toys (17 -> 12 frames), steadier
  outlines in some places, but more small overlaps (817 -> 1,310) and held-out score 0.827 vs 0.836. Same counts, same speed.
Tried and left off (made things worse in our tests): `runtime.place_anchor`, `runtime.merge_split`, `runtime.fast_masks`.

## 1.3.1 (2026-11-25)
Same model as 1.3.0 (`best_seg_v4_ep20.pt`). Three rule fixes, two team requests. Tested on our 15 labelled videos (model outputs
cached, counts compared frame by frame with our labels) and in full on 3 test videos + duck_new_video3:
- Counts right over all 15 labelled videos: 88.1 % -> 99.1 % of frames.
- `runtime.swap_check` (new): one mask briefly covering two touching toys could hand the two IDs back the wrong way round. When a
  hidden toy takes a mask again, a seen neighbour of its kind is checked and the two IDs swap back if that fits clearly better.
  Fired twice in 15 videos, both checked by eye as right (b4be IDs 96.6 -> 99.9 %, 14-41 95.0 -> 96.6 %).
- `runtime.jump` (new): many toys vanishing / appearing at once with no hand seen (a cut in the video, camera bumped, view blocked)
  is treated like a hand moment; toys not found then are missing (before: kept as "hidden" and still counted). Fires only at the
  one real cut in our 15 videos.
- `runtime.reid_max_cost` 3.0 (new, runtime only): a toy put back in a new pose (on its side / back) is taken as the missing toy
  coming back, not a new toy. A really added toy is still reported as added (seen in our long Farhan video).
- Team request: mask-leak anomalies (`false_mask`, `mask_missing`) off - `output.mask_anomalies.use: false` (true = as before).
- Team request: `id_events` in each result - every ID change the app makes (new / back / missing / swapped / sudden_jump) with a
  thumbnail of that toy at that moment.
Package = our runtime: counts identical frame by frame on Farhan_1790 (1636 frames), b4be (627), 12-45 (1668).
Known (model, not fixed by rules): a part of a toy can sit in a touching neighbour's mask (beaks, heads), two touching dark ducks
can get one mask, and a toy the model has not learned well can be split into 2-3 masks (duck_new_video3: the yellow block duck
-> 2 extra ducks from warm-up on, so the expected count is learned 2 too high). A runtime rule to merge such pieces was tested
and rejected: in our 15 videos it would merge real different toys 50-130x more often than it would fix a split. Being fixed
through training (next model). Also: two look-alike toys can still swap IDs after a hand moves the toys around.

## 1.3.0 (2026-11-25)
New model + faster: `weights/best_seg_v4_ep20.pt` (v4: v3 trained further on more and corrected frames) replaces
`best_seg_v3.pt`, and the toy clean-up (one mask per toy) is ~5x faster (config `toy_cleanup.fast: true`; same rule,
identical output on 1086 of 1086 frames tested, 112 -> 22 ms per frame). Model scores on our held-out test frames
(mask mAP50-95): 0.929 -> 0.950, tray outline 0.936 -> 0.991.
Tested (RTX 4050 Laptop, 1920x1080): Farhan_1790 3258 frames, counts identical frame by frame to our runtime with the
same model (1636 of 1636 frames compared), 6.4 fps (median latency 141 ms, 90% under 187 ms), no overlay.
Our runtime on our 3 test videos (overlay video written): 3.6 - 6.2 fps (before, model v2_ft + old clean-up: 2.9 - 4.6), counts 100 %.
Known: two toy-ID swaps not seen with our earlier model v2_ft (not compared with v3) (12-45: two toys swap IDs after a hand moment; b4be: two toys swap
for 43 labelled frames). Counts are not affected. Being fixed for the next version.

## 1.2.2 (2026-11-19)
Fix: `false_mask` was still reported up to 1 s after one of the two masks had gone (team feedback, duck_new_video3 f178:
"9 on 10" with no double mask). Now only while both masks are there and overlap.
New: ANOMALY reason `mask_missing` - a toy counted on the tray has no mask and lies inside another toy's mask for >= 0.5 s
(one mask over two toys): reported with the toy's ID, the mask it is in, a picture of that area and its template.
Config `output.mask_anomalies.missing_min_s`. Tested: team clip 4 alarms (#10 inside #9, incl. f178), Farhan_1790 / 12-45
none, b4be 1 (a duck fully behind the tall die). Counts, IDs and pauses unchanged from 1.2.1.

## 1.2.1 (2026-11-18)
Fix: an arm resting beside the tray no longer pauses counting because of a single-frame jump of its mask. An arm without
a MediaPipe hand now counts as a hand only when seen on >= 2 frames within 0.2 s (`runtime.hand.arm_alone_min_frames`,
`arm_alone_window_s`; MediaPipe hands already had this rule). Tested: team clip duck_new_video3 6 s false pause -> none;
every real hand pause in our 3 test videos kept (counts 100 %), b4be IDs 94.98 -> 97.98 %. Nothing else changed.

## 1.2.0 (2026-11-18)
New: `mask_anomalies` + ANOMALY reason `false_mask` - two masks on one toy (two toy masks overlapping >= 30 % for >= 0.5 s;
the less confident one is reported with a picture of that part only). Config `output.mask_anomalies`.
`expected_duck_count` can be set per run: `reset(fps, expected_duck_count=17)` (or config `output.expected_duck_count`);
with 18 ducks on the tray and 17 expected, the newest duck ID is `excess_ids` and the status ANOMALY `too_many_ducks`.
New setting `runtime.hand.arm_inside_rim_frac` (off). Counts, IDs and pauses unchanged from 1.1.0.

## 1.1.0 (2026-11-18)
New in the results: `status` (WARMING / HAND / NORMAL / ANOMALY) + `reasons`, `expected_duck_count` (learned at warm-up),
`missing_ids` / `missing_other_ids`, `added_ids` / `added_count`, `excess_ids` / `excess_count`, `other_ids`, `thumbnails`,
per-toy `confidence` + `min_confidence`, `latency_ms`, `fps`. Templates of every toy (`tc.templates()` + files in `templates/`).
New config section `output`. Counts, IDs and pauses unchanged from 1.0.0 (checked frame by frame).

## 1.0.0 (2026-11-18)
First version. Model `weights/best_seg_v3.pt`. Rule (a) on (`runtime.quick_margin: 0.3`).
