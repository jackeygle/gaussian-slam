"""Official TUM settings (configs/tum/splatam.py); only the sequence, seed, paths and logging differ."""
import os, sys
sys.path.insert(0, "configs/tum")
from importlib.machinery import SourceFileLoader
config = SourceFileLoader("official", "configs/tum/splatam.py").load_module().config
s, seed = os.environ["SEQ"], int(os.environ["SEED"])            # e.g. fr3_walking_xyz
cam = {"fr1": "freiburg1_desk", "fr3": "freiburg3_long_office_household"}[s[:3]]
config.update(workdir=os.environ["OUT"], run_name=f"{s}_s{seed}", seed=seed, use_wandb=False)
config["data"].update(basedir=os.environ["GS_ROOT"] + "/third_party/tum_links", sequence=f"rgbd_dataset_freiburg{s[2:]}",
                      gradslam_data_cfg=f"./configs/data/TUM/{cam}.yaml", num_frames=int(os.environ.get("NFRAMES", -1)))
