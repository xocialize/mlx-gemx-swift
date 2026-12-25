# mlx-gemx-swift

NVIDIA [GEM-X](https://github.com/NVlabs/GEM-X) (video of a person to body motion) in Swift on MLX. So far this is **step 2 of the port plan** (bridge
AB-P-0022): the motion model, and the geometry that turns its output into a moving skeleton. It starts from GEM-X's 2D points and pose features. The
two image models that make those, reading a video, and writing a clip are not here yet.

Local and unpublished, with no remote: who owns the port and which licences are accepted is still open. Until then the LICENSE and its copyright line are placeholders.

| Target | What it does |
|---|---|
| `GEMXMotion` | Plain Swift in 64-bit floats, no MLX: conditions, decoding, a build's skeleton, the way through the room, the foot step, and step 1's rules (`Tidy`) |
| `GEMXNetwork` | The motion model: 12 layers, 512 wide |
| `GEMXConvert`, `TorchCheckpoint` | NVIDIA's checkpoint to safetensors, on the user's Mac |
| `gemx-smoke` | The checks against NVIDIA's code |

## The checks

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

## Running them

```bash
swift build -c release --product gemx-smoke && .build/release/gemx-smoke convert && .build/release/gemx-smoke all
```

The reference results are in the trial folder (`GEM-X-trial/step2`, or `$GEMX_REF`), made with the trial's Python by `Tools/dump.py`, `skeleton_table.py`
and `rules_ref.py`, in that order. `swift test` covers what needs none of NVIDIA's files.

## Limits

- One person, 30 frames a second. NVIDIA's code takes other rates before the foot step; this refuses nothing yet, so the caller must resample.
- `Tidy` is for a camera that stands still.
- The skeleton tables (0.6 MB, from SOMA's Apache-2.0 body files) are made by Python. Whether to ship them or work them out on the user's Mac is open.
- A build whose bones come out as a mirror image is refused; NVIDIA switches to another method. None of the 241 builds tried did.
