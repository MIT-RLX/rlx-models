// ORB-SLAM3 monocular-inertial runner with per-requested-frame output.
// Stdin: one ASCII FRAME header, ASCII IMU rows, then width*height gray bytes.
// A pose is emitted only when the author tracker reports OK. No gap filling.
#include <System.h>
#include <ImuTypes.h>
#include <opencv2/core.hpp>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 4) {
        std::cerr << "usage: mono_inertial_stream vocab settings output.csv\n";
        return 2;
    }
    ORB_SLAM3::System slam(argv[1], argv[2], ORB_SLAM3::System::IMU_MONOCULAR, false);
    std::ofstream out(argv[3]);
    if (!out) return 3;
    out << "frame,time,state,imu_ready,gauge_valid,r00,r01,r02,r10,r11,r12,r20,r21,r22,cx,cy,cz\n";
    out << std::setprecision(12);
    int received = 0, posed = 0;
    bool gauge_started = false, gauge_lost = false;
    std::string header;
    while (std::getline(std::cin, header)) {
        if (header.empty()) continue;
        std::istringstream h(header);
        std::string marker;
        int frame, width, height, nimu;
        double time;
        h >> marker >> frame >> time >> width >> height >> nimu;
        if (!h || marker != "FRAME" || width <= 0 || height <= 0 || nimu < 0) {
            std::cerr << "invalid frame header: " << header << "\n";
            return 4;
        }
        std::vector<ORB_SLAM3::IMU::Point> imu;
        imu.reserve(nimu);
        for (int i = 0; i < nimu; ++i) {
            std::string line;
            if (!std::getline(std::cin, line)) return 5;
            std::istringstream v(line);
            double t;
            float ax, ay, az, gx, gy, gz;
            v >> t >> ax >> ay >> az >> gx >> gy >> gz;
            if (!v) return 6;
            imu.emplace_back(ax, ay, az, gx, gy, gz, t);
        }
        cv::Mat image(height, width, CV_8UC1);
        std::cin.read(reinterpret_cast<char *>(image.data), width * height);
        if (!std::cin) return 7;
        const auto Tcw = slam.TrackMonocular(image, time, imu);
        const int state = slam.GetTrackingState();
        const bool imu_initialized = slam.IsImuInitialized();
        if (gauge_started && !imu_initialized && !gauge_lost) {
            gauge_lost = true;
            std::cerr << "metric map reset at frame " << frame << "; later poses lack a geographic handoff\n";
        }
        const bool imu_ready = state == 2 && imu_initialized;
        const bool gauge_valid = !gauge_lost;
        out << frame << ',' << time << ',' << state << ',' << int(imu_ready) << ',' << int(gauge_valid);
        bool wrote_pose = false;
        if (imu_ready && gauge_valid) {
            const auto Twc = Tcw.inverse();
            const auto R = Twc.rotationMatrix();
            const auto C = Twc.translation();
            bool finite = true;
            for (int i = 0; i < 3; ++i) {
                finite &= std::isfinite(C[i]);
                for (int j = 0; j < 3; ++j) finite &= std::isfinite(R(i, j));
            }
            if (finite) {
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) out << ',' << R(i, j);
                for (int i = 0; i < 3; ++i) out << ',' << C[i];
                ++posed;
                gauge_started = true;
                wrote_pose = true;
            }
        }
        if (!wrote_pose)
            for (int i = 0; i < 12; ++i) out << ",nan";
        out << '\n';
        ++received;
        if (received % 100 == 0) {
            out.flush();
            std::cerr << "frame " << frame << " posed " << posed << '/' << received << "\n";
        }
    }
    slam.Shutdown();
    out.flush();
    std::cerr << "done posed " << posed << '/' << received << "\n";
    return 0;
}
