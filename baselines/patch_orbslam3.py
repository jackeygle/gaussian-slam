"""Small changes to the official ORB-SLAM3 source (commit 4452a3c). Run once, outside the container."""
from pathlib import Path
R = Path("third_party/ORB_SLAM3"); p = R / "src/System.cc"; s = p.read_text(encoding="utf-8"); a, b = s.index("void System::SaveTrajectoryTUM"), s.index("void System::SaveKeyFrameTrajectoryTUM")
if "GetMap()->GetId()" not in s[a:b]:                    # which map a pose belongs to
    old = '<< " " << q.w() << endl'; assert s[a:b].count(old) == 1
    p.write_text(s[:a] + s[a:b].replace(old, '<< " " << q.w() << " " << pKF->GetMap()->GetId() << endl') + s[b:], encoding="utf-8")
for p in [R / "CMakeLists.txt", *R.glob("Thirdparty/*/CMakeLists.txt")]:      # one build for all nodes, same alignment in every library
    s = p.read_text(encoding="utf-8").replace("-march=native", "-march=haswell")
    if p.parent == R and "orb_live" not in s: s += "\nadd_executable(orb_live ${PROJECT_SOURCE_DIR}/../../baselines/orb_live.cc)\ntarget_link_libraries(orb_live ${PROJECT_NAME} pthread)\n"
    p.write_text(s, encoding="utf-8")
