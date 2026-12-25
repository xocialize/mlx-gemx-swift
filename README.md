# mlx-gemx-swift

NVIDIA [GEM-X](https://github.com/NVlabs/GEM-X) in Swift on MLX: a video of one person, up to 60 seconds, to the motion of their body as a VRM Animation clip (`.vrma`), which VRM programs
play. It runs on the command line (`gemx`) and as an [MLXEngine](https://github.com/xocialize/mlx-engine-swift) package (`MLXGEMX`), which answers the engine's `motionCapture` capability (contract
1.72.0, mlx-engine-swift 0.88.0). For [Gaea](https://github.com/xocialize-code/gaea) there is a plugin: [gaea-plugin-gem-x](https://github.com/xocialize-code/gaea-plugin-gem-x).

- **Speed and memory:** 1.3 s for each second of 1080p video on an M5 Max, 4.1 GB at most.
- **How close:** joints 5.2 and 5.6 cm off on average, on two sets of films whose motion is known.
- **What it doesn't do:** fingers, a face, a camera that moves, or more than one person at a time. Somebody sitting on the floor comes out about 10 cm too high. [Limits](#limits) has the rest.
- **It needs** macOS 26 and Apple silicon, and 10.8 GB on the disk for the weights.

## Licences

**The code is Apache-2.0,** the most open licence it can have, since most of it is translated from Apache-2.0 code (`NOTICE`). `Sources/TorchCheckpoint` is wholly our own and may also be used under MIT.

**The weights are not part of this package.** They are fetched from [NVIDIA's own page](https://huggingface.co/nvidia/GEM-X) and converted on the user's Mac, and three sets of terms come with them:

| Terms | Why | In short |
|---|---|---|
| [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) | GEM-X is NVIDIA's | Commercial use is allowed. Whoever passes the weights on passes on the licence and its notice |
| [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) | Both image models are further-trained versions of Meta's DINOv3 | "Built with DINOv3" is shown. No military, weapons, nuclear or espionage use |
| [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE) | The image models may come from Meta's SAM 3D Body. NVIDIA doesn't state it, so this is kept to in case | The same uses are ruled out |

Each clip says that it is AI-generated and carries these terms (`MotionClip.Credit.gemx`). This is our reading, not legal advice; the licences themselves count. This project is not affiliated with or endorsed by NVIDIA or Meta.

## What is in it

| Target | What it does |
|---|---|
| `GEMXMotion` | Plain Swift in 64-bit floats, no MLX: conditions, decoding, a build's skeleton, the way through the room, the foot step, step 1's rules (`Tidy`), and the clip (`MotionClip`) |
| `GEMXImages` | The two image models. 2D points: DINOv3 ViT-H/16+ and two upsampling layers, 77 maps. Pose features: the same architecture with other weights and a six-layer decoder, 1024 numbers |
| `GEMXNetwork` | The motion model: 12 layers, 512 wide |
| `GEMXVideo` | Reads a video on a timeline of 30 pictures a second, finds the largest person (Apple's Vision) and follows them by their own points, makes the cut-outs, and joins all of it |
| `gemx` | That on the command line |
| `GEMXConvert`, `TorchCheckpoint` | NVIDIA's files, checked and made into safetensors in 16 or 32 bits, on the user's Mac |
| `MLXGEMX` | The engine package: weights, progress, cancelling, memory |
| `gemx-smoke` | The checks against NVIDIA's code |

The rest of this file is the record of how the port was checked, step by step, with the limits set beforehand and what missed them. "The plan" is our own port plan, and numbers such as AB-P-0022
are records of ours; neither is public. "The trial" is a folder with NVIDIA's Python version, the test films and its results, which isn't public either.

## Step 2: the motion model and the geometry

The gate from the plan: from the saved inputs, on the CPU, joints within 0.1 mm and 0.01° of NVIDIA's, before and after the foot step, no yes/no switch
different, clips under and over 120 frames. 38 saved runs, plus three made from them (1,500 frames, two frames, one frame); 19 of the 41 are over 120
frames. Every number is the worst over all frames and joints.

| | Against NVIDIA's functions in 64 bits | Against NVIDIA's saved results (32 bits) |
|---|---|---|
| Model output, 655 numbers | | 0.00004 standard deviations, none of its yes/no switches different (497,700) |
| Joints before the foot step | **0.0035 mm, 0.0003°** | 4.2 mm, 0.31° |
| Joints after the foot step | **0.023 mm, 0.0084°** | 4.4 mm, 0.53° |
| Step 1's rules, from NVIDIA's numbers | | 0.0007 mm, 0.0004° |
| Bones, 200 random builds | | 0.004 mm |

**Missed as written, met against NVIDIA's functions in 64 bits.** The plan's gate names the saved results. NVIDIA's own functions, run in 64 bits, differ from NVIDIA's saved
files by the same 4.2 and 4.4 mm. Two causes:
- With a camera that stands still, NVIDIA's 32-bit `acos` finds a turn of 0.03° in a fifth to a third of the frames, and they add up (`Tools/why.py`).
  With those set to zero, 32 and 64 bits agree to 0.0001° in all 30 runs with a still camera. The eight with a moving camera differ by up to 0.18° in the same
  step and were not taken apart.
- The foot step has a yes/no at 0.06°, below what 32 bits can tell. Moving its input by one part in ten million moves NVIDIA's own result by 0.2 to 0.5 mm
  (1.1 mm in the 1,500-frame clip).

How the 64-bit reference is made: NVIDIA's decoding, world path and foot step are called with 64-bit numbers. The joint chain under them is a rewrite
in `Tools/dump.py`, because NVIDIA's runs in 32 bits only; it is within 0.0007 mm of NVIDIA's.

The clip is to be made from the output before the foot step, with step 1's rules in its place. Made that way, our motion is within 0.7 mm and 0.36° of step 1's own, and it picks the same path rule in all 39 clips.

The checks notice mistakes: leaving out the 120-frame window, the wrong GELU, leaving out the 0.06° rule, and reading the contacts one frame late each fail.

Speed: about 10 ms for a second of video on the CPU, so the model does not need the graphics card. There the model's output is just as close, but in one clip
(`sit.fov35`) the tiny difference crosses the foot step's 0.06° yes/no: 0.058 mm and 0.0106°, just over the limit.

## Step 3: the two image models

The gate from the plan: each stage against its saved output, fed the reference's own input. Encoder within 1e-4 (relative, 32 bits); 2D points within 0.1 px,
with at most 1 in 1,000 of the sure ones flipped; through step 2, joints within 1 mm. Six whole clips (493 frames, 37,961 points, chosen before any result), on
the graphics card. The reference is NVIDIA's code on the CPU. The last column is NVIDIA's own code on the graphics card against that same reference.

| Worst over the six clips | Limit | Swift | NVIDIA against itself |
|---|---|---|---|
| Pose encoder | 1e-4 | 0.8e-4: met | 0.9e-4 |
| Pose features | | 2.0e-5 | 1.7e-5 |
| 2D-point encoder | 1e-4 | 81e-4: **missed** | 83e-4 |
| Points that didn't flip | 0.1 px | exactly the same: met | exactly the same |
| Sure points that flipped | 1 in 1,000 | 1.9 (71 of 37,127): **missed** | 1.5 (56) |
| Joints before the foot step | 1 mm | 6.6 mm: **missed** | 6.6 mm |
| Joints after step 1's rules | 1 mm | 6.3 mm: **missed** | 6.3 mm |
| The same, average over all frames | | 0.21 mm | 0.15 mm |
| Joints with Swift's pose features and NVIDIA's 2D points | 1 mm | 0.002 mm: met | |

So the flipped points alone make the 6.6 mm: with Swift's 2D points and NVIDIA's pose features it is 6.6 mm again.

**Why no port can meet the missed ones.** The 2D-point model was trained with its positions, queries and keys rounded to 16 bits in every layer. A number that lands on the other
side of a rounding step changes by 0.4 to 0.8 %, and 32 layers build on it. Moving the input of NVIDIA's own encoder by one part in ten million moves its output by 31e-4 to 68e-4. The pose
encoder, the same architecture without the rounding, moves by 0.1e-4. A point flips when two neighbouring cells of its map are nearly level: it then moves by a quarter of a cell or
more (at most 8.8 px here).

**That it is rounding and not a mistake** shows in the parts, each fed NVIDIA's own input so that nothing builds up (`gemx-smoke parts`):

| Part | Limit | Off by |
|---|---|---|
| 16-bit position table, 16-bit turning of queries and keys | 0 | 0 |
| Each of the 2D-point encoder's 32 layers | 1e-4 | 0.3e-4 at most |
| The whole 2D-point encoder with the rounding switched off, against NVIDIA's code with it switched off | 1e-4 | 0.2e-4 |
| Map head; pose decoder | 1e-4 | 0.004e-4 each |
| Points read from NVIDIA's own maps | 0 px | 0 |

The checks notice mistakes. Exact periods instead of the saved ones, the other model's norm constant, the first five tokens left unrounded, and an approximate GELU in the pose decoder each
fail a limit in `parts`; left and right not swapped in the mirror image fails four limits in `clips` that pass without it. Because `clips` can't meet the plan's limits, it also checks that the port
is at most 1.5 times as far from NVIDIA's CPU as NVIDIA's graphics card is. I added that limit after seeing the results. It compares the worst value over all six clips, and for the joints both come from `getup`, so a fault that leaves
another clip under about 9 mm would pass it: `sit` alone is at 4.2 times before the foot step (2.4 mm against 0.6), and the average at 1.4. The parts are the sharper check.

Which points flip is chance, so the count varies. With the cut-outs moved by one part in ten million, three tries each: 58, 56 and 52 in Swift, 60, 63 and 59 in NVIDIA's code on the
graphics card (`gemx-smoke flips`, `images_ref.py flips`). Over those tries the joints are
off by 0.18 mm on average in Swift and 0.17 in NVIDIA's code. Single clips scatter more: after step 1's rules `getup` is at 0.5 to 6.3 mm in Swift and 1.1 to 6.4 in NVIDIA's code. **One clip leans to one side:** `sit` came out at 2.5 mm in three of
four Swift runs and 0.6 in the fourth, but at 0.5 to 0.6 in all four of NVIDIA's. The same Swift code gives both answers, so it is a near-level map again, but I can't say the odds are the same on both sides.

On the CPU, `eight --cpu` gives 0 of 616 points flipped and the 2D-point encoder 57e-4 off.

Speed: 55 ms a frame for the 2D points and 38 ms for the pose features, in 32 bits, four frames at a time, with the graphics card to itself: 2.8 s for a second of video. 16-bit weights are not in
Swift yet. GPU memory was 9.0 GB at most, with both models and the reference results loaded.

**A silent trap:** the rotary periods are the rounded ones saved in the file (1.3359375, 1.78125, ...), not powers of 100. (The bias of the queries, keys and values is zero in both
files, so the port has none, and the converter refuses a file where it would count.)

Left out: NVIDIA's pose model also gives a pose, a build and a camera for each frame. The motion model only reads the 1024 numbers they are made from.

## Step 4: from a video file to joints

The gate from the plan: on the films with known motion, joints at most 5.2 cm off on the nine and 5.6 on the five. Written down before any Swift score: Swift counts as doing what Python does when each
average is within 0.10 cm of Python's, on the same files.

| Joints off, cm: nine films, five films | Python (step 1) | Swift | Swift further off by |
|---|---|---|---|
| NVIDIA's own squares, Swift's reading and cut-out | 5.13, 5.53 | 5.22, 5.64 | 0.09 (met), 0.11 (**missed**) |
| Finding and following the person | 5.27, 5.57 | 5.36, 5.72 | 0.09 (met), 0.15 (**missed**) |
| The same, from the original files (Python read re-encoded copies) | | 5.23, 5.60 | -0.04, 0.03 (met) |

**The gate as written:** missed on the copies (5.36, 5.72). On the original files, which is what a user gives, the nine are at 5.23 (missed by 0.03) and the five at 5.60 (at the limit).

**Where the 0.1 cm comes from: how Apple turns the video into pictures.** Given the pictures OpenCV made from the same files, Swift is 0.02 to 0.05 cm *better* than Python in all four averages, so the
cut-outs, models and following do what Python's do (`gemx-smoke raw`). In NVIDIA's squares, by who read the file:

| | OpenCV's pictures | Apple's | Films worse with Apple's |
|---|---|---|---|
| Re-encoded copies | 5.11, 5.50 | 5.22, 5.64 | 13 of 14 |
| Original files | 5.12, 5.41 | 5.17, 5.49 | 11 of 14 |

The two are equally sharp and in the same place (within 0.005 px, two films); Apple's is about 1 level of 255 brighter. That isn't the reason: 1 level darker scores the same (5.22, 5.64). Which detail does it is not known.
Apple's reading is kept, because it is the system's own and handles HDR, and on original files the loss is 1 to 1.5 % of the error.

Each new part against step 1's Python (`gemx-smoke video`, `gemx-smoke odd`):

| Part | Limit | Off by |
|---|---|---|
| Both cut-outs, 32 squares, also over the picture's edge | 1e-5 | 0 |
| Squares made from step 1's points, 24 films | 0.001 px | 0 |
| Vision's box, the frame the following begins in, and the number of frames, 24 films | 1 px, the same | 0, the same |
| Other formats (15, 24, 29.97 and 60 a second, uneven times, quarter turns, mirrored, HDR): each picture against ffmpeg's `fps=30`, forwards and backwards | the same picture | the same, 12 files |

A video longer than 60 seconds, one with nobody in it, and a file that isn't a video are each refused with a plain message. The walking film in the upright formats is 4.6 to 5.1 cm off (4.7 as it was). HDR here is a copy made from an ordinary film, not one from a phone.

**Following for 45 seconds,** five stock clips, against Apple's detector looking at every frame by itself, and twelve pictures of each looked at:

- A dancer, a boxer, and somebody walking away until they are small: the two boxes overlap in every frame where Apple's detector sees anybody. In the third that is only the first 715 or so of 1,310 frames; in the pictures the following still has them at the end.
- A breakdancer who walks into an empty street and out again: followed through the floor work; in two of 1,180 frames the boxes don't touch. 129 frames at the two empty ends are said to be doubtful.
- **A skateboarder filmed with a hand-held wide lens: the person is lost.** The following begins near the end. It is off the person in 965 frames, all of them among the 1,189 of 1,359 that are said to be doubtful. Nobody is looked for again once lost.
  *Corrected in step 6:* that every such frame is flagged was luck. In 16 bits the following happens to find somebody again most times (159 doubtful), and in about 35 frames that is a bystander, followed with confidence and **not flagged**.
  *Corrected in step 8:* this video was called "edited, with cuts" here until then. **It has none:** it is one shot. The camera whirls and the person is small, and that is what loses them.

Ten real clips (the re-encoded copies): joints 0.2 to 1.5 cm from step 1's Python, 0.55 on average. The largest are the two where Python had read the camera's turns and this takes it as still (1.5 and 1.1).

Speed, with the graphics card to itself, in 32 bits: a minute of 1080 x 1920 video takes 196 s, all told, so 3.3 s for a second of video: 66 ms a frame for the 2D points (one frame at a time, since each square comes from the
frame before), 40 ms for the pose features, and next to nothing for the rest. A five-second clip takes 17 s. Memory peaks at 6.6 GB, the same for both, since one image model is loaded at a time and a video is never held whole.

## Step 5: the clip

`MotionClip` writes VRM Animation 1.0: 22 bones resting in the T-pose, a key for every frame, 30 a second. Only the hips move; the rest turn. The floor is at 0, the clip starts over the origin, and the hips rest at this
person's own height, from which a player works out how far to move a character of another size. Fingers, eyes and jaw are left out, so a program keeps its own. Beside it goes `<film>.contacts.json`: for each frame, how sure
GEM-X is that each foot, the toes and each hand stay where they are until the next frame (0 to 1).

Set against the Python converter (our own `kimodo-to-vrma`), from the same Swift motion: the 14 films, the ten real clips and the five of 45 seconds, 9,658 frames. The limits were written down before any Swift clip.
`Tools/clip_check.py` reads both files with a reader that shares nothing with either writer; `Tools/clip_three.mjs` plays them on an avatar in three-vrm.

| Worst over all bones and frames | Limit | Result |
|---|---|---|
| Bones against Python's clip | 0.1 mm, 0.01° | 0, 0: the stored numbers are the same in all 29 |
| 21 of the 22 bones against GEM-X's own joints | 0.1 mm | 0.003 mm |
| **The head** against GEM-X's own | 0.1 mm | **7.5 mm** in the worst frame, 0.2 to 3.4 on average in a clip (**missed**); Python's clip is the same |
| Every bone by exactly 180° about six axes, alone and carrying the rest | 0.001°, 0.1 mm | met, in the unit tests, on a real person's skeleton and in three-vrm |
| In three-vrm 3.7.0, on Spec: bones against Python's clip; turns against `gemx`'s numbers | 0.1 mm, 0.01° | 0; 0.00001°. No warnings |
| VRM Animation's schemas; fingers, eyes, jaw | valid; none | valid; none |
| Contacts against GEM-X's output | the four decimals written | met |
| The 14 films scored again from these files | step 4's, to 0.01 cm | the same: 5.23 and 5.60, on the copies 5.36 and 5.72 |

**Why the head misses:** SOMA has two neck joints and VRM has one neck bone. The bone points exactly at the head and the head keeps its own turn, but a neck that bends in the middle gets shorter and one bone can't.
No `.vrma` can do better without moving a bone other than the hips, which the format forbids.

In the Animation Studio's page (built 2026-12-24) four clips opened and played, one of 45 seconds. It puts a foot up to 83 mm into the floor in the sitting film: the character's legs aren't the person's, and the studio corrects that for `.bvh` and `.fbx` only.
An avatar without an upper chest (such as the sample Seed-san) loses that bone's part of the lean in three-vrm, whoever wrote the clip.

The checks notice mistakes: neighbouring keys on opposite sides, the old way of taking signs at a half turn, the numbers of a turn in the wrong order, and a neck that ignores its second joint each fail a unit test; an arm 0.02° off and contacts one frame late fail `clip_check.py`.

**Who made it:** the file says it is AI-generated and names the model (`asset.extras.mes`, as MES's Motion profile asks), with the licence, notice and attribution of NVIDIA's weights there and in `asset.copyright` (`MotionClip.Credit.gemx`).

## Step 6: 16 bits and the engine package

The pass marks were written into the plan before any 16-bit or package run. All of it on an M5 Max, release build.

| | Mark | Result |
|---|---|---|
| 16 bits on the 14 films, against 32 | 0.1 cm worse at most, each film and each average | met: 5.23 and 5.60 cm, the same; the worst film 0.014 cm worse |
| 16 bits on the ten real clips: joints against 32 bits | 0.1 cm on average in each clip | **missed in six of ten**: 0.27 cm on average, 0.78 in the worst clip |
| Converted numbers against NVIDIA's rounded by NumPy | the same | the same: 1.77 billion |
| Weights from an empty folder through the engine | fetched, checked, converted; nothing the second time | met: 7.1 GB in 125 s with the conversion (4.5 s), then 0.4 s |
| A damaged file; a conversion cut short at three moments | refused; nothing half made | met; it stops within 0.02 s |
| Cancelled in the reading, both image models' loading, the 2D points, the pose features, the motion | stops within 1 s, memory back within 0.1 GB, the next run the same | met: 0.05 s at most; memory within 0.25 s |
| Progress | at most 3 s without a report, nothing backwards | met: 0.8 s at most |
| The package's clip against `gemx`'s | the same file | the same numbers, three clips; the 14 films score the same |
| A minute of 1080p | 4.6 s for each second of video | met: **1.29** (77.5 s in all; it was 196) |
| Memory | declared isn't below measured | met: 4.12 GB at most for a minute of 1080p, 4.13 in 4K, 3.73 for five seconds; declared 4.8 |
| The engine's own checks: MAT, CAN, FIT | pass | pass |
| The engine's list, C0 to C13 | all but C1 and C2 | **C1, C2, C3 and C5 don't pass**: below |

**Why the real clips miss, and what it means.** The 2D-point model gives a different answer for next to no reason (step 3), and following a person builds on it from frame to frame. Changing one pixel in a hundred by one level of 255, which nobody
can see, moves the joints of the same ten clips by 0.17 cm on average *in 32 bits*, 0.57 in the worst clip, and four of the ten miss the same mark (`gemx-smoke nudged`). So the mark was stricter than the model is steady. 16 bits
moves them somewhat more than that. Which of the two is nearer to the truth can't be told on real clips; on the films with known motion neither is.

**What is in 16 bits:** the two image encoders. The small heads after them, and the motion model, stay in 32, as in step 1. Speed by part: 26 ms a frame for the 2D points (it was 66), 14 for the pose features (40).

**What was left at step 6** is step 7: then the engine had no capability for motion, so the package stood in on `videoAnalysis` and C1, C2, C3 and C5 couldn't pass.

NVIDIA's files stay beside the conversion: 10.8 GB together, of which 3.7 are used.

### Step 7: on the engine's own capability

`MLXGEMX` answers `motionCapture` (contract 1.72.0; bridge AB-A-0439), with everything typed: the span (`start`, `end`), whom to follow (`subject`), the camera, the lens, the gaps, others in view, and nobody found as an answer rather than an error.
It declares: 60 seconds at most, a still camera, a subject, a field of view, contacts, a path through the room, the same answer every time; no fingers. (Since step 8 it notices cuts too.)

| Check, through a real engine (`gemx-smoke engine`) | Result |
|---|---|
| The 14 films with known motion | the clips and contacts are the ones step 6 gave: no number differs |
| The ten real clips | pass; 1.3 to 1.4 s for each second, 3.75 GB at most; others in view noticed in the three that have them |
| Part of a video (1 to 3 s) | 60 frames, 3.2 s |
| A point on somebody else | follows them: in r28 the bystander by the wall and not the dancer, in r69 the one at the back. An empty corner finds nobody |
| Nobody in the video | an answer without a motion, not an error |
| Cancelled in each stage | stops within 0.08 s; the next run gives the same clip |
| Refusals (ten: too long, past the end, a moving camera, a mode, not a video, …) | right |

**Whoever stands still in a video whose camera moves still travels**: the bystander in r28 goes 3.9 m, since the camera counts as standing still. It is so for everybody it follows, and shows most on somebody who stands.

### Step 8: cuts, and a signed app

**Hard cuts are noticed** (`GEMXVideo/Cuts.swift`): the clip is made as before, and `cutFound` says that there is more than one shot. Each picture is made small (48 blocks across the long side) and compared with the one before, letting parts of it move and the light change;
a cut is a step that stands out from the steps around it and changes at least 40 % of the picture. Nothing starts afresh after a cut. Fades and dissolves aren't looked for.

| Check | Limit | Result |
|---|---|---|
| 120 joins, in 24 videos made of pieces of stock clips | 98 in 100, within a frame | 118 (98.3 %) |
| 114 stock clips, one shot each but two | none wrongly | 1 reported, rightly; one real jump cut missed |
| 30 single shots: the 14 films, the ten real clips, the longer ones | none | none (the made minute has a real join, which is found) |
| 69 stock videos not used before the rule was set | at most 1 in 50 clips wrongly | before the last condition 54 of 344 reports were wrong, 48 of them captions; with it, 12 of 293 |
| Time | 2 % of a run | 0.7 % (0.3 ms a picture in 1080p) |

The first two were used to set the rule, and the fourth to set its last condition (40 % of the picture), so **no untouched set is left** and the numbers flatter it. Among those 69 it missed about 13 clear cuts, ten of them between nearly black shots.
The 12 wrong ones: seven captions in one video, a title fading, light leaks, and photos laid over each other. In the 54 of those videos that are one shot, nothing was reported.

**The motion model runs in a signed app.** It used MLXNN's `silu` and `gelu`, which are compiled: on the processor MLX builds a library while running and loads it, and macOS refuses that under the hardened runtime. They are plain operations now. Every check of step 2 gives what it gave.
A run from a terminal doesn't show this; the plugin's `scripts/check-plugin.sh` does.

The Gaea plugin is `gaea-plugin-gem-x`, whose README has the checks through Gaea.

## Running it

```bash
swift build -c release --product gemx
.build/release/gemx --weights FOLDER --out FOLDER film.mp4 ...      # --fov 35 if the lens is known
```

`FOLDER` for the weights holds `points`, `pose`, `motion` and `skeleton` (`.safetensors`), as `gemx-smoke weights` makes them from a folder with NVIDIA's four files, or as the engine package leaves them in the models folder. `film.vrma` and `film.contacts.json` come out. With `--numbers` also `film.safetensors`: each of the 77 joints' turns, the hips,
the resting skeleton, the joints' places, and the 2D points and squares they came from (see `Result.write`). Step 4's scripts and the clip check read that one.

## Running the checks

```bash
swift build -c release --product gemx-smoke && .build/release/gemx-smoke convert && .build/release/gemx-smoke all
.build/release/gemx-smoke convert-images && .build/release/gemx-smoke parts
.build/release/gemx-smoke video && .build/release/gemx-smoke odd            # step 4's parts; odd needs ffmpeg
.build/release/gemx-smoke cuts film.mp4 ...                                   # step 8: the cuts in each, and what finding them costs
.build/release/gemx-smoke weights NVIDIA WEIGHTS                              # step 6: checked and converted, in 16 bits; --32 for 32
.build/release/gemx-smoke engine --store MODELS --cancel --same GEMX film.mp4  # the package through a real engine; an empty MODELS fetches 7.1 GB from NVIDIA
.build/release/gemx-smoke clip NUMBERS SWIFT && python Tools/clip_check.py NUMBERS SWIFT PYTHON            # step 5; reports the head as MISSED
.build/release/gemx-smoke eight; .build/release/gemx-smoke clips; .build/release/gemx-smoke flips   # the first two report the missed limits as FAIL
```

`GEMX_REF` names the folder with the reference results (the trial's `step2`; without it `GEM-X-trial/step2` here), and `GEMX_TRIAL` the trial's folder for the scripts in `Tools`. They are made with the trial's Python by `Tools/dump.py`, `skeleton_table.py`
and `rules_ref.py`, in that order, in `GEM-X-trial/step3` by `Tools/images_ref.py` (its first lines say how), and in `step4` by `Tools/video_ref.py`. The scores need the trial's converter and the Animation Studio (`step4/convert.py`, `step1/score.sh`). `swift test` covers what needs none of NVIDIA's files.

## Limits

- One person, the largest in any frame, and up to 60 seconds. Other frame rates are brought to 30 by leaving out or repeating pictures, as NVIDIA's code does.
- A person who is lost (a cut, a whirling camera, or walking out and back in) isn't looked for again. The frames are named, not repaired: the joints in them are made up. It may also come to follow somebody else, sure of itself, and then nothing says so. A hard cut is reported, but the clip still runs across it.
- Videos stored at a slant or with pixels that aren't square are refused.
- `Tidy` is for a camera that stands still.
- The skeleton tables (0.6 MB, from SOMA's Apache-2.0 body files) come with the package, made once by `Tools/skeleton_table.py`.
- A build whose bones come out as a mirror image is refused; NVIDIA switches to another method. None of the 241 builds tried did.
