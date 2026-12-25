# mlx-gemx-swift

NVIDIA [GEM-X](https://github.com/NVlabs/GEM-X) (video of a person to body motion) in Swift on MLX. So far this is **steps 2 and 3 of the port plan** (bridge
AB-P-0022): the two image models, the motion model, and the geometry that turns its output into a moving skeleton. It starts from cut-outs of the person.
Finding the person in a video, cutting them out, and writing a clip are not here yet.

Local and unpublished, with no remote: who owns the port, and the terms of the model weights, are still open. **The code is Apache-2.0,** the most open licence it can have, since most of it is translated from Apache-2.0 code (NOTICE).
`Sources/TorchCheckpoint` is wholly our own and may also be used under MIT. The weights are not part of this package and keep NVIDIA's and Meta's terms.

| Target | What it does |
|---|---|
| `GEMXMotion` | Plain Swift in 64-bit floats, no MLX: conditions, decoding, a build's skeleton, the way through the room, the foot step, and step 1's rules (`Tidy`) |
| `GEMXImages` | The two image models. 2D points: DINOv3 ViT-H/16+ and two upsampling layers, 77 maps. Pose features: the same architecture with other weights and a six-layer decoder, 1024 numbers |
| `GEMXNetwork` | The motion model: 12 layers, 512 wide |
| `GEMXConvert`, `TorchCheckpoint` | NVIDIA's checkpoints to safetensors, on the user's Mac |
| `gemx-smoke` | The checks against NVIDIA's code |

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

## Running them

```bash
swift build -c release --product gemx-smoke && .build/release/gemx-smoke convert && .build/release/gemx-smoke all
.build/release/gemx-smoke convert-images && .build/release/gemx-smoke parts
.build/release/gemx-smoke eight; .build/release/gemx-smoke clips; .build/release/gemx-smoke flips   # the first two report the missed limits as FAIL
```

The reference results are in the trial folder (`GEM-X-trial/step2`, or `$GEMX_REF`), made with the trial's Python by `Tools/dump.py`, `skeleton_table.py`
and `rules_ref.py`, in that order, and in `GEM-X-trial/step3` by `Tools/images_ref.py` (its first lines say how). `swift test` covers what needs none of NVIDIA's files.

## Limits

- One person, 30 frames a second. NVIDIA's code takes other rates before the foot step; this refuses nothing yet, so the caller must resample.
- The cut-outs come from NVIDIA's code here: 256 x 192 and 256 x 256, normalised. Making them is step 4.
- `Tidy` is for a camera that stands still.
- The skeleton tables (0.6 MB, from SOMA's Apache-2.0 body files) are made by Python. Whether to ship them or work them out on the user's Mac is open.
- A build whose bones come out as a mirror image is refused; NVIDIA switches to another method. None of the 241 builds tried did.
