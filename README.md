# Gaussian-splatting SLAM with moving people

A moving RGB-D camera works out where it is and builds a 3D map of the room at the same time.
People walking through the picture are left out of both, and the finished map can be searched with words.
Nothing is trained on the scenes; the only networks are pretrained ones for finding people and naming objects.

![Camera, map with people kept, map with people removed](media/with_without_people.jpg)

*Left: camera. Middle: people kept, the camera path (red) drifts away from the true one (grey). Right: people removed.*

**[Demo video (84 s)](media/demo.mp4)**

## How it works

1. **Map.** The room is stored as many small coloured, semi-transparent balls (isotropic 3D Gaussians), drawn with `gsplat`.
2. **Tracking.** For each frame, start from image-feature matching or constant velocity, whichever explains the image better. Then adjust the camera pose until the drawn map matches the real colour and depth.
3. **Making it hold.** Far depth counts less because the sensor is noisier there, auto-exposure changes are cancelled, and pixels with extreme errors are ignored.
4. **People.** Mask R-CNN marks people; those pixels are used neither for tracking nor for the map.
5. **Getting lost.** A jump of more than 10 cm or 10° between frames is treated as lost. The map is frozen until the camera recognises a place it has seen.
6. **Loop closure (optional, after the run).** Feature matches between frames that see the same place correct the whole path at once.
7. **Search.** SAM 2.1 cuts views into pieces, SigLIP 2 describes them, and pieces seen from several views are joined into 3D objects. A phrase returns the closest object.

The alternation of tracking, adding Gaussians and refining the map follows [SplaTAM](https://github.com/spla-tam/SplaTAM). Excluding moving things from Gaussian SLAM is also established work, for example [WildGS-SLAM](https://github.com/GradientSpaces/WildGS-SLAM). The SLAM code in `gslam/` is written for this project.

## Results

Camera position error (ATE RMSE) in cm on TUM RGB-D. Lower is better. Mean of 3 seeds, with [min, max].

**Still rooms**

| Sequence | SplaTAM | Ours | Ours + loop closure |
|---|---|---|---|
| fr1_desk * | 1.90 [1.88, 1.92] | 1.71 [1.70, 1.72] | **1.48** [1.47, 1.50] |
| fr1_desk2 | 4.71 [4.67, 4.77] | 3.64 [3.44, 3.80] | **3.25** [3.12, 3.36] |
| fr1_room | 8.13 [7.89, 8.57] | 7.95 [6.15, 11.29] | **5.94** [3.48, 10.77] |

**People walking**, same frames for every method, with the scale of each path also fitted to the ground truth

| Sequence | SplaTAM | WildGS-SLAM † | Ours | Ours + loop closure |
|---|---|---|---|---|
<!-- walking -->
| walking_xyz * | 28.56 [28.39, 28.82] | **1.22** [1.22, 1.22] (n=2) | **1.22** [1.20, 1.23] | 1.76 [1.75, 1.76] |
| walking_static | 2.38 [2.35, 2.42] (n=2) | 0.45 [0.44, 0.45] (n=2) | **0.41** [0.41, 0.41] | 0.54 [0.54, 0.54] |
| walking_halfsphere | 42.35 [40.47, 44.24] (n=2) | 1.43 [1.43, 1.43] (n=2) | **1.39** [1.38, 1.40] | 1.51 [1.51, 1.53] |
| walking_rpy * | 14.65 [14.07, 15.65] | **3.06** [2.96, 3.15] (n=2) | 3.64 [3.59, 3.72] | 3.41 [3.33, 3.53] |

\* Used while tuning our settings (also walking_xyz and walking_rpy). The loop-closure weights were chosen by looking at the error on all seven sequences, so that column is optimistic.
† Uses colour only; we also use depth. Its scale cannot be known from colour alone, which is why this table fits the scale for everyone.
Without fitting the scale, ours is 1.21 (xyz), 0.43 (static), 1.77 (halfsphere) and 3.82 (rpy).

- SplaTAM is not designed for moving people, so its numbers show how hard these videos are, not how it compares with dynamic methods. One run each of static and halfsphere ran out of memory on a 32 GB GPU, so those are means of 2.
- WildGS-SLAM shows the mean of 2 runs (seeds 43 and 45). With seed 44 its mapping process crashed early on all four sequences, so those runs have no result.
- All methods were run by us with the authors' code and TUM settings.

**Search by words** (hand-drawn boxes, fixed before the first query)

| Scene | Best match on the right object's place | Outline overlap (IoU) above 0.25 |
|---|---|---|
| fr1_desk | 16 / 16 | 14 / 16 |
| walking_xyz | 18 / 22 | 17 / 22 |
| walking_halfsphere | 12 / 18 | 9 / 18 |

![Search results](media/find.jpg)

## What does not work yet

- **Not real time.** About 2 seconds per frame on a V100.
- **Loop closure does not always help.** It makes walking_xyz and walking_static worse, because the matches themselves are off by 1–3 cm. Choosing per run by which corrected map looks more like the camera images picked the more accurate path in only 6 of 21 runs, so that idea was dropped.
- **fr1_room varies a lot between seeds.** One run stays above 10 cm even after loop closure.
- **walking_rpy** is lost for 24 of 864 frames before it recovers. Those frames are counted in the error.
- **Only people are removed.** Other moving things are handled just by ignoring extreme errors.
- **Search** sometimes takes a mouse for a keyboard.

## Run it

Needs an NVIDIA GPU, PyTorch, `gsplat` 1.5.3, OpenCV, SciPy, `transformers` and `ffmpeg`. `env.sh` and `sbatch/` hold the setup for our Slurm cluster; submit those jobs from the repository root (`mkdir -p logs` first). Elsewhere, put the repository on `PYTHONPATH`.
Put [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) sequences in `data/tum/`, named as in the tables (`fr3_walking_xyz`).

```bash
python scripts/segment_people.py data/tum/fr3_walking_xyz
python scripts/run_slam.py data/tum/fr3_walking_xyz --out results/xyz --remove-people \
    --feature-init --weight-depth track --exposure --reject-outliers --recover
python scripts/show_3d.py results/xyz                                   # turntable video
python scripts/build_semantics.py data/tum/fr3_walking_xyz results/xyz
python scripts/query_map.py data/tum/fr3_walking_xyz results/xyz --text "keyboard"
python -m pytest tests                                                  # two tests need fr1_desk
```

The tables come from `scripts/table.py` and `scripts/table_dynamic.py`. For SplaTAM, `scripts/splatam_tum.py` goes into its `configs/tum/` as `ours.py`.
