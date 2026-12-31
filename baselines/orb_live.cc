// Plays a recording at true speed into ORB-SLAM3 (RGB-D), like scripts/live_tum.py does with our system:
// images are in memory first, and while tracking is busy only the newest waiting image is kept.
// orb_live vocabulary settings folder images.txt out_prefix [rate]      images.txt: time colour depth depth_limit
#include <System.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>
using namespace std; using Clock = chrono::steady_clock;
int main(int c, char **v) {
    if (c < 6) { cerr << "orb_live vocabulary settings folder images.txt out_prefix [rate]\n"; return 1; }
    string root = string(v[3]) + "/", out = v[5]; double rate = c > 6 ? atof(v[6]) : 1; cv::setNumThreads(4);
    vector<double> T; vector<string> A, B; vector<int> far; { ifstream f(v[4]); string l; while (getline(f, l)) { stringstream s(l); double t; string a, b; int m; if (s >> t >> a >> b >> m) { T.push_back(t); A.push_back(a); B.push_back(b); far.push_back(m); } } }
    int n = T.size(); vector<cv::Mat> I(n), D(n); atomic<int> next{0}; vector<thread> pool;
    for (int k = 0; k < 6; k++) pool.emplace_back([&] { for (int i; (i = next++) < n;) { I[i] = cv::imread(root + A[i]); D[i] = cv::imread(root + B[i], cv::IMREAD_UNCHANGED); if (far[i]) D[i].setTo(0, D[i] >= far[i]); } });
    for (auto &t : pool) t.join();
    for (int i = 0; i < n; i++) if (I[i].empty() || D[i].empty()) { cerr << "cannot read " << A[i] << endl; return 1; }
    ORB_SLAM3::System slam(v[1], v[2], ORB_SLAM3::System::RGBD, false);
    mutex m; condition_variable cv_; int slot = -1; bool over = false; Clock::time_point came;
    auto ms = [](Clock::duration d) { return chrono::duration<double, milli>(d).count(); };
    thread camera([&] { auto t0 = Clock::now(); for (int i = 0; i < n && rate > 0; i++) { this_thread::sleep_until(t0 + chrono::duration_cast<Clock::duration>(chrono::duration<double>((T[i] - T[0]) / rate))); lock_guard<mutex> g(m); slot = i; came = Clock::now(); cv_.notify_one(); } lock_guard<mutex> g(m); over = true; cv_.notify_one(); });
    ofstream f(out + "_live.txt"); f.precision(17); int i = -1;
    while (true) {
        Clock::time_point at;
        if (rate > 0) { unique_lock<mutex> g(m); cv_.wait(g, [&] { return slot >= 0 || over; }); if (slot < 0) break; i = slot; slot = -1; at = came; }
        else { if (++i == n) break; at = Clock::now(); }
        auto t = Clock::now(); Eigen::Matrix4f P = slam.TrackRGBD(I[i], D[i], T[i]).inverse().matrix(); auto done = Clock::now();
        f << i << " " << slam.GetTrackingState() << " " << ms(done - t) << " " << ms(done - at); for (int r = 0; r < 3; r++) for (int k = 0; k < 4; k++) f << " " << P(r, k); f << "\n";
    }
    camera.join(); f.close(); slam.Shutdown(); slam.SaveTrajectoryTUM(out + "_final.txt"); return 0;
}
