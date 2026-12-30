# Gaussian-splatting SLAM with moving people

A moving RGB-D camera works out where it is and builds a 3D map of the room at the same time.
People walking through the picture are left out of both, and the finished map can be searched with words.
It runs in real time as a ROS 2 node. Nothing is trained on the scenes; the only networks are pretrained ones for finding people and naming objects.

![Camera, map with people kept, map with people removed](media/with_without_people.jpg)

*Left: camera. Middle: people kept, the camera path (red) drifts away from the true one (grey). Right: people removed.*

**[Demo video (84 s)](media/demo.mp4)**

There are two versions that share the same map:

- **Real time** (`gslam/live.py`, `ros2_ws/`): about 25 ms per image on a V100, finds itself again after getting lost, corrects its path when it comes back to a known place, saves and loads maps.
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

Tracking never waits for the slower work; these run side by side:

| Part | What it does | When |
|---|---|---|
| Tracking | Optical flow gives a first pose. The map is drawn once and the image aligned with it (Gauss-Newton in C++/CUDA). | every image |
| Map | Adds Gaussians and refines the map | about every 10 images |
| People | A small network (LR-ASPP, 11 ms) gives the tracker a mask of the same image, computed while the optical flow runs. Mask R-CNN gives the map a more accurate one. | every image / map images |
| Places | ORB features of earlier views, to recognise where the camera is; corrects path and map | when lost / every map image |

**When it gets lost** the map is left alone and every image is looked up among the earlier views. A match only counts if the map confirms it.
If nothing is recognised for about a second, it starts a separate map with its own origin and joins the two when it is sure how they fit.

**When it comes back to a known place** the drift collected on the way is removed from the whole path and map while tracking goes on.
Every new map image is compared with all earlier ones, however far away they are believed to be. Places that look alike are a real danger, so a match counts only if

1. the image points fit in both directions,
2. the two depth images fit when laid over each other,
3. three such matches ask for the same correction.

Position error in cm at true recording speed, without fitting the scale. *At once*: the pose given for each image when it arrived. *Corrected*: the same path as known at the end of the run. While a separate map is not joined yet, its poses have another origin, which makes *at once* large for robots 1 and 2. Mean over the seeds [min, max]. Different from the tables further down, images that arrive too fast are dropped, as with a real camera.

| Rooms (3 seeds) | At once | Corrected | Images dropped | Time per image |
|---|---|---|---|---|
| fr1_desk * | 1.8 | 1.8 [1.8, 1.8] | 0.3% | 26 ms |
| fr1_desk2 | 4.3 | 4.3 [4.2, 4.4] | 1.7% | 29 ms |
| fr1_room * | 7.3 | 6.7 [6.6, 6.9] | 2.5% | 28 ms |
| fr3_long_office | 2.6 | 2.1 [1.8, 2.3] | 0.0% | 22 ms |
| walking_static | 0.7 | 0.7 [0.7, 0.7] | 0.0% | 20 ms |
| walking_xyz * | 2.6 | 2.2 [2.1, 2.3] | 0.1% | 24 ms |
| walking_halfsphere * | 3.6 | 2.8 [2.8, 2.9] | 0.1% | 27 ms |
| walking_rpy * | 6.1 | 5.7 [4.8, 6.8] | 2.6% | 30 ms |

| Large scenes | Path | Seeds | At once | Corrected | Path connected | Time per image |
|---|---|---|---|---|---|---|
| Flat 1 (BundleFusion apt0) † | 82 m | 3 | 8.4 | 7.9 [6.9, 9.4] | 100% | 28 ms |
| Flat 2 (BundleFusion apt1) † | 85 m | 3 | 5.8 | 5.7 [5.6, 5.9] | 100% | 27 ms |
| Hall, round trip (fr2_large_with_loop) * | 50 m | 3 | 158 | 20.5 [17.4, 22.9] | 98% | 21 ms |
| Hall, one way (fr2_large_no_loop) * ‡ | 33 m | 6 | 27 | 25.7 [10.1, 36.7] | 97% or more | 21 ms |
| Robot 1 (fr2_pioneer_slam) * | 40 m | 6 | 40 | 18.7 [12.9, 29.3] | 93% or more | 20 ms |
| Robot 2 (fr2_pioneer_slam2) * | 22 m | 6 | 164 | 9.6 [7.6, 11.4] | 94% or more | 18 ms |
| Robot 3 (fr2_pioneer_slam3) * | 19 m | 6 | 13 | 11.4 [6.4, 25.3] | 97% or more | 19 ms |

\* Looked at while tuning: how to mask people was chosen on the four walking sequences, the rules for large scenes on the hall and robot recordings. Those numbers are optimistic. The other recordings were run alongside to check that nothing got worse, so none is completely unseen.\
† The reference path comes from another reconstruction (BundleFusion), not from a measuring system. 2 to 3% of the images were dropped.\
‡ The true position is only known at the very start and end. In between the path is off by 30 to 150 cm, so this small number is partly luck.

**Masks must be on time.** (Measured before loop closure was added, 6 seeds.) Mask R-CNN alone is accurate, but its masks reach the tracker about 7 images late, even when moved along with the camera. Whoever walks past close to the camera then drags it along:

| Error in cm | Late, accurate masks | Rough masks in time |
|---|---|---|
| walking_static | 1.36 | **0.77** |
| walking_xyz | 3.25 | **2.95** |
| walking_halfsphere | 7.52 | **5.47** |
| walking_rpy | 11.62 | **5.52** |

- **30% of the images lost at random** (before loop closure)**:** walking_rpy goes from 5.5 to 6.9 cm; on the other six the mean error rises by about 10% at most.
- **Camera covered for 0.5, 1 and 2 s** (before loop closure)**:** on fr1_desk the error afterwards is 1.3 cm, against 85 cm without place recognition. In fr1_room the camera comes back somewhere new, so a separate map is started; it was joined in 6 of 6 runs, with 9 to 11 cm error over the whole path. On walking_halfsphere and walking_rpy the error afterwards is 9 to 11 cm.
- **Over ROS 2** at true speed, one run each, at once / corrected: walking_xyz 2.3 / 2.2 cm, walking_rpy 5.4 / 5.2, fr1_room 6.0 / 5.1, flat 2 5.9 / 5.9, hall round trip 72 / 20, robot 1 36 / 17. Robot 2 gives 13 cm for the corrected path; its second half is only connected near the end, so half of its poses are not published at once. It takes 30 to 53 ms from camera image to published pose, and 2 to 13% of the images get no pose in the other recordings.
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
- **Drift until a place is seen again.** On the hall round trip the pose is off by more than a metre before the loop closes. Only afterwards is the path corrected.
- **Large halls against the light.** The depth camera measures only a fifth of the image there. This is where the one-way hall recording goes wrong, and nothing tried so far fixed it.
- **Results in large scenes vary** from run to run, because which images are dropped depends on timing.
- **Search by words** only works with maps of the accurate version.
- **Loop closure does not always help.** It makes walking_xyz and walking_static worse, because the matches themselves are off by 1–3 cm. Choosing per run by which corrected map looks more like the camera images picked the more accurate path in only 6 of 21 runs, so that idea was dropped.
- **fr1_room varies a lot between seeds.** One run stays above 10 cm even after loop closure.
- **walking_rpy** is lost for 24 of 864 frames before it recovers. Those frames are counted in the error.
- **Only people are removed.** Other moving things are handled just by ignoring extreme errors.
- **Search** sometimes takes a mouse for a keyboard.

## Run it

Needs an NVIDIA GPU, PyTorch, `gsplat` 1.5.3, OpenCV, SciPy, `transformers` and `ffmpeg`. `env.sh` and `sbatch/` hold the setup for our Slurm cluster; submit those jobs from the repository root (`mkdir -p logs` first). Elsewhere, put the repository on `PYTHONPATH`.
Put [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) sequences in `data/tum/`, named as in the tables (`fr3_walking_xyz`). For the two flats, unpack [BundleFusion](https://graphics.stanford.edu/projects/bundlefusion/) `apt0` and `apt1` and run `scripts/index_bundlefusion.py`.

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
