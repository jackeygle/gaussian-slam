# Gaussian-splatting SLAM with moving people

A moving RGB-D camera works out where it is and builds a 3D map of the room at the same time.
People walking through the picture are left out of both, and the finished map can be searched with words.
It runs in real time as a ROS 2 node. Nothing is trained on the scenes; the only networks are pretrained ones for finding people and naming objects.

![Camera, map with people kept, map with people removed](media/with_without_people.jpg)

*Left: camera. Middle: people kept, the camera path (red) drifts away from the true one (grey). Right: people removed.*

**[Demo video (84 s)](media/demo.mp4)**

There are two versions that share the same map:

- **Real time** (`gslam/live.py`, `ros2_ws/`): about 25 ms per image on a V100, finds itself again after getting lost, saves and loads maps.
- **Accurate** (`gslam/slam.py`): about 2 s per image, with loop closure after the run and search by words.

This is a research prototype, tested on recordings played at their true speed. It has not been on a real robot.

## How the accurate version works

1. **Map.** The room is stored as many small coloured, semi-transparent balls (isotropic 3D Gaussians), drawn with `gsplat`.
2. **Tracking.** For each frame, start from image-feature matching or constant velocity, whichever explains the image better. Then adjust the camera pose until the drawn map matches the real colour and depth.
3. **Making it hold.** Far depth counts less because the sensor is noisier there, auto-exposure changes are cancelled, and pixels with extreme errors are ignored.
4. **People.** Mask R-CNN marks people; those pixels are used neither for tracking nor for the map.
5. **Getting lost.** A jump of more than 10 cm or 10° between frames is treated as lost. The map is frozen until the camera recognises a place it has seen.
6. **Loop closure (optional, after the run).** Feature matches between frames that see the same place correct the whole path at once.
7. **Search.** SAM 2.1 cuts views into pieces, SigLIP 2 describes them, and pieces seen from several views are joined into 3D objects. A phrase returns the closest object.

The alternation of tracking, adding Gaussians and refining the map follows [SplaTAM](https://github.com/spla-tam/SplaTAM). Excluding moving things from Gaussian SLAM is also established work, for example [WildGS-SLAM](https://github.com/GradientSpaces/WildGS-SLAM). The SLAM code in `gslam/` is written for this project.

## The real-time version

![RViz](media/rviz.jpg)

*RViz while the recording plays: map, camera path and camera image, all over ROS 2 topics.*

Tracking never waits for the slower work; four things run side by side:

| Part | What it does | When |
|---|---|---|
| Tracking | Optical flow gives a first pose. The map is drawn once and the image aligned with it (Gauss-Newton in C++/CUDA). | every image |
| Map | Adds Gaussians and refines the map | about every 10 images |
| People | A small network (LR-ASPP, 11 ms) gives the tracker a mask of the same image, computed while the optical flow runs. Mask R-CNN gives the map a more accurate one. | every image / map images |
| Places | ORB features of earlier views, to recognise where the camera is | when lost |

**When it gets lost** the map is left alone and every image is looked up among the earlier views. A match only counts if the map confirms it.
If nothing is recognised for about a second, it starts a separate map with its own origin and joins the two once a known place is seen twice with the same answer.

Position error in cm at true recording speed, without fitting the scale. Mean of 6 seeds [min, max]. Different from the tables below, images that arrive too fast are dropped, as with a real camera.

| Sequence | Error | Images dropped | Time per image, mean (95th percentile) |
|---|---|---|---|
| fr1_desk * | 1.84 [1.82, 1.86] | 0.0% | 23 ms (36) |
| fr1_desk2 | 4.18 [4.01, 4.30] | 0.6% | 26 ms (41) |
| fr1_room | 6.54 [6.29, 6.75] | 2.4% | 26 ms (44) |
| walking_static | 0.77 [0.76, 0.79] | 0.0% | 17 ms (26) |
| walking_xyz * | 2.95 [2.69, 3.13] | 0.0% | 19 ms (28) |
| walking_halfsphere | 5.47 [5.30, 5.67] | 0.0% | 22 ms (31) |
| walking_rpy * | 5.52 [4.97, 6.06] | 0.5% | 24 ms (39) |

\* Used while tuning. How to mask people was chosen on the four walking sequences.

**Masks must be on time.** Mask R-CNN alone is accurate, but its masks reach the tracker about 7 images late, even when moved along with the camera. Whoever walks past close to the camera then drags it along:

| Error in cm | Late, accurate masks | Rough masks in time |
|---|---|---|
| walking_static | 1.36 | **0.77** |
| walking_xyz | 3.25 | **2.95** |
| walking_halfsphere | 7.52 | **5.47** |
| walking_rpy | 11.62 | **5.52** |

- **30% of the images lost at random:** walking_rpy goes from 5.5 to 6.9 cm; on the other six the mean error rises by about 10% at most.
- **Camera covered for 0.5, 1 and 2 s:** on fr1_desk the error afterwards is 1.3 cm, against 85 cm without place recognition. In fr1_room the camera comes back somewhere new, so a separate map is started; it was joined in 6 of 6 runs, with 9 to 11 cm error over the whole path. On walking_halfsphere and walking_rpy the error afterwards is 9 to 11 cm.
- **Over ROS 2** at true speed, one run each: walking_xyz 2.42 cm, walking_halfsphere 5.40 cm, walking_rpy 6.23 cm, fr1_room 6.21 cm, with 36 to 50 ms from camera image to published pose. Up to 10% of the poses are missing there.
- **Continuing in a saved map:** fr1_desk2 in the map of fr1_desk gives 2.75 cm.

## Results of the accurate version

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
| walking_xyz * | 28.56 [28.39, 28.82] | **1.22** [1.22, 1.22] | **1.22** [1.20, 1.23] | 1.76 [1.75, 1.76] |
| walking_static | 2.38 [2.35, 2.42] (n=2) | 0.45 [0.44, 0.45] | **0.41** [0.41, 0.41] | 0.54 [0.54, 0.54] |
| walking_halfsphere | 42.35 [40.47, 44.24] (n=2) | 1.44 [1.43, 1.46] | **1.39** [1.38, 1.40] | 1.51 [1.51, 1.53] |
| walking_rpy * | 14.65 [14.07, 15.65] | **3.07** [2.96, 3.15] | 3.64 [3.59, 3.72] | 3.41 [3.33, 3.53] |

\* Used while tuning our settings (also walking_xyz and walking_rpy). The loop-closure weights were chosen by looking at the error on all seven sequences, so that column is optimistic.
† Uses colour only; we also use depth. Its scale cannot be known from colour alone, which is why this table fits the scale for everyone.
Without fitting the scale, ours is 1.21 (xyz), 0.43 (static), 1.77 (halfsphere) and 3.82 (rpy).

- SplaTAM is not designed for moving people, so its numbers show how hard these videos are, not how it compares with dynamic methods. One run each of static and halfsphere ran out of memory on a 32 GB GPU, so those are means of 2.
- WildGS-SLAM shows seeds 43, 45 and 46. With seed 44 its mapping process crashed early on all four sequences, so 46 was run in its place.
- All methods were run by us with the authors' code and TUM settings.

**Search by words** (hand-drawn boxes, fixed before the first query)

| Scene | Best match on the right object's place | Outline overlap (IoU) above 0.25 |
|---|---|---|
| fr1_desk | 16 / 16 | 14 / 16 |
| walking_xyz | 18 / 22 | 17 / 22 |
| walking_halfsphere | 12 / 18 | 9 / 18 |

![Search results](media/find.jpg)

## What does not work yet

- **Real time costs accuracy.** With people walking, the error of the real-time version is about 1.5 to 3 times that of the slow one.
- **Loop closure in real time is off by default** (`--loops`, ROS parameter `close_loops`). It corrects path and map while running without slowing the tracker, but in these single rooms the matches are hardly better than the tracking: after the covered camera it improves fr1_room from 10.2 to 9.6 cm and makes the walking sequences up to 0.7 cm worse. Large scenes have not been tried yet.
- **Search by words** only works with maps of the accurate version.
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
python -m pytest tests                                                  # some tests need a GPU and fr1_desk
```

Real time, without and with ROS 2 Jazzy (`ros_env.sh` runs a command in our ROS container; with ROS installed, leave it out):

```bash
python scripts/live_tum.py data/tum/fr3_walking_xyz --tag try
cd ros2_ws && colcon build && source install/setup.bash && cd ..
ros2 launch gaussian_slam_ros tum.launch.py recording:=$PWD/data/tum/fr3_walking_xyz rviz:=true
```

Add `save_map:=map.npz` or `load_map:=map.npz` to keep a map or continue in one. The node takes any registered colour and depth images, not only recordings.

The tables come from `scripts/table.py` and `scripts/table_dynamic.py`. For SplaTAM, `scripts/splatam_tum.py` goes into its `configs/tum/` as `ours.py`.
