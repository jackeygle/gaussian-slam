// Plays a recording at true speed into RTAB-Map (RGB-D), like scripts/live_tum.py does with our system.
// As in its ROS nodes: odometry on every image it can keep up with, map and loop closure in a second thread at a lower rate.
// rtabmap_live folder images.txt camera.txt out_prefix rate [RTAB-Map parameter, value]...
// images.txt: time colour depth depth_limit      camera.txt: fx fy cx cy k1 k2 p1 p2 k3 depth_units_per_metre
#include <rtabmap/core/Memory.h>
#include <rtabmap/core/Odometry.h>
#include <rtabmap/core/OdometryInfo.h>
#include <rtabmap/core/Optimizer.h>
#include <rtabmap/core/Rtabmap.h>
#include <rtabmap/utilite/ULogger.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>
using namespace std; using namespace rtabmap; using Clock = chrono::steady_clock;
struct Seen { int image; Transform odom; };
struct Work { SensorData data; Transform pose; cv::Mat cov; int image; };
int main(int c, char **v) {
    if (c < 6) { cerr << "rtabmap_live folder images.txt camera.txt out_prefix rate [parameter value]...\n"; return 1; }
    ULogger::setType(ULogger::kTypeConsole); ULogger::setLevel(ULogger::kError);
    string root = string(v[1]) + "/", out = v[4]; double rate = atof(v[5]); cv::setNumThreads(4);
    ParametersMap par; for (int k = 6; k + 1 < c; k += 2) { if (!Parameters::getDefaultParameters().count(v[k])) { cerr << "unknown parameter " << v[k] << endl; return 1; } par[v[k]] = v[k + 1]; }
    double q[10]; { ifstream f(v[3]); for (double &x : q) if (!(f >> x)) { cerr << "bad camera.txt\n"; return 1; } }
    vector<double> T; vector<string> A, B; vector<int> far; { ifstream f(v[2]); string l; while (getline(f, l)) { stringstream s(l); double t; string a, b; int m; if (s >> t >> a >> b >> m) { T.push_back(t); A.push_back(a); B.push_back(b); far.push_back(m); } } }
    cv::Mat K = (cv::Mat_<double>(3, 3) << q[0], 0, q[2], 0, q[1], q[3], 0, 0, 1), D(1, 5, CV_64F, q + 4), m1, m2; bool bent = cv::countNonZero(D) > 0;
    if (bent) cv::initUndistortRectifyMap(K, D, cv::Mat(), K, cv::Size(640, 480), CV_32FC1, m1, m2);
    int n = T.size(); vector<cv::Mat> I(n), Z(n); atomic<int> next{0}; atomic<bool> bad{false}; vector<thread> pool;
    for (int k = 0; k < 6; k++) pool.emplace_back([&] { for (int i; (i = next++) < n;) {
        cv::Mat a = cv::imread(root + A[i]), z = cv::imread(root + B[i], cv::IMREAD_UNCHANGED); if (a.empty() || z.empty()) { bad = true; continue; }
        if (far[i]) z.setTo(0, z >= far[i]);
        if (bent) { cv::remap(a, a, m1, m2, cv::INTER_LINEAR); cv::remap(z, z, m1, m2, cv::INTER_NEAREST); }
        z.convertTo(Z[i], CV_16U, 1000 / q[9]); I[i] = a; } });
    for (auto &t : pool) t.join();
    if (bad || !n) { cerr << "cannot read the images\n"; return 1; }
    CameraModel cam("camera", q[0], q[1], q[2], q[3], CameraModel::opticalRotation(), 0, cv::Size(640, 480));      // poses are of the camera centre, x forward
    float hz = Parameters::defaultRtabmapDetectionRate(); Parameters::parse(par, Parameters::kRtabmapDetectionRate(), hz);
    unique_ptr<Odometry> odom(Odometry::create(par)); Rtabmap map; map.init(par, "");
    mutex m, w; condition_variable cv_, wake; int slot = -1; bool over = false, end = false, fresh = false; Clock::time_point came;
    unique_ptr<Work> work; Transform fix = Transform::getIdentity(); std::map<int, Seen> node; vector<double> slam_ms;
    auto ms = [](Clock::duration d) { return chrono::duration<double, milli>(d).count(); };
    thread mapper([&] { while (true) {
        unique_ptr<Work> x; bool start; { unique_lock<mutex> g(w); wake.wait(g, [&] { return work || end; }); if (!work) return; x = move(work); start = fresh; fresh = false; }
        auto t = Clock::now(); if (start) map.triggerNewMap();
        bool ok = map.process(x->data, x->pose, x->cov); slam_ms.push_back(ms(Clock::now() - t));
        if (ok) { node[map.getLastLocationId()] = {x->image, x->pose}; lock_guard<mutex> g(w); fix = map.getMapCorrection(); }
        if (rate <= 0) wake.notify_all(); } });
    thread camera([&] { auto t0 = Clock::now(); for (int i = 0; i < n && rate > 0; i++) { this_thread::sleep_until(t0 + chrono::duration_cast<Clock::duration>(chrono::duration<double>((T[i] - T[0]) / rate))); lock_guard<mutex> g(m); slot = i; came = Clock::now(); cv_.notify_one(); } lock_guard<mutex> g(m); over = true; cv_.notify_one(); });
    ofstream f(out + "_live.txt"); f.precision(9); int i = -1, first = -1; double last = -1e9; vector<Transform> O(n); vector<int> part(n, 0); int now = 0;
    while (true) {
        Clock::time_point at;
        if (rate > 0) { unique_lock<mutex> g(m); cv_.wait(g, [&] { return slot >= 0 || over; }); if (slot < 0) break; i = slot; slot = -1; at = came; }
        else { if (++i == n) break; at = Clock::now(); }
        auto t = Clock::now(); SensorData data(I[i], Z[i], cam, i + 1, T[i]); OdometryInfo info; Transform p = odom->process(data, &info), P;
        bool reset = first >= 0 && !info.reg.covariance.empty() && info.reg.covariance.at<double>(0, 0) >= 9999; if (first < 0) first = i;
        { lock_guard<mutex> g(w); if (reset) { fresh = true; now++; }
          if (!p.isNull()) { P = fix * p; O[i] = p; part[i] = now;
            if (T[i] - last >= 1 / hz || fresh) { last = T[i]; data.setId(0); work.reset(new Work{data, p, info.reg.covariance.clone(), i}); wake.notify_all(); } } }
        auto done = Clock::now(); if (P.isNull()) P = Transform::getIdentity();
        f << i << " " << (p.isNull() ? 3 : 2) << " " << ms(done - t) << " " << ms(done - at); for (int k = 0; k < 12; k++) f << " " << P.data()[k]; f << "\n";
    }
    camera.join(); { lock_guard<mutex> g(w); end = true; wake.notify_all(); } mapper.join(); f.close();
    // The path as known at the end: every image hangs on the map node before it.
    std::map<int, Transform> best, raw; multimap<int, Link> L, R; map.getGraph(best, L, true, true); map.getGraph(raw, R, false, true); std::map<int, int> piece; for (auto &x : best) piece[x.first] = 0;
    unique_ptr<Optimizer> opt(Optimizer::create(par)); int pieces = 1;
    for (auto &x : raw) if (x.first > 0 && !piece.count(x.first)) {      // parts that were never joined to the last one
        std::map<int, Transform> a, b; multimap<int, Link> l; opt->getConnectedGraph(x.first, raw, R, a, l); if (a.size() > 1) b = opt->optimize(x.first, a, l); if (b.empty()) b = a; b[x.first] = b.count(x.first) ? b[x.first] : x.second;
        for (auto &y : b) if (!piece.count(y.first)) { piece[y.first] = pieces; best[y.first] = y.second; } pieces++; }
    vector<pair<int, int>> at; for (auto &x : node) if (best.count(x.first)) at.push_back({x.second.image, x.first}); sort(at.begin(), at.end());
    ofstream g(out + "_final.txt"); g << fixed; g.precision(9);
    for (int k = 0; k < n; k++) if (!O[k].isNull()) {
        int id = 0; for (auto &a : at) if (part[a.first] == part[k] && (a.first <= k || !id)) id = a.second; if (!id) continue;
        Transform p = best[id] * node[id].odom.inverse() * O[k]; Eigen::Quaternionf r = p.getQuaternionf(); g << T[k] << " " << p.x() << " " << p.y() << " " << p.z() << " " << r.x() << " " << r.y() << " " << r.z() << " " << r.w() << " " << piece[id] << "\n"; }
    double s = 0, top = 0; for (double x : slam_ms) { s += x; top = max(top, x); }
    int loops = 0; for (auto &x : R) loops += x.second.type() != Link::kNeighbor; cout << "map updates " << slam_ms.size() << ", " << s / max<size_t>(1, slam_ms.size()) << " ms (max " << top << "), nodes " << best.size() << ", parts " << pieces << ", loop links " << loops << ", odometry resets " << now << endl;
    map.close(false); return 0;
}
