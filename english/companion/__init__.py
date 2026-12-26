"""Companion code package for Computational Photography on Android Systems (English Edition).

All textbook companion modules, real-device Android Camera2 capture scripts,
lab runners, and integrated project runners live under `english/companion/`,
organized by chapter (`chapter_01/` .. `chapter_18/`), shared device harness
(`common/`), and Appendix A projects (`projects/`).

Run any module from the repository root:
    PYTHONPATH=english python3 -m companion.chapter_01.foundations --output /tmp/out
"""

CHAPTER_MODULES: dict[str, list[str]] = {
    "ch01": [
        "chapter_01/foundations.py",
        "chapter_01/capture_ch01.py",
        "chapter_01/analyze_ch01.py",
        "chapter_01/run_lab_l01.py",
    ],
    "ch02": [
        "chapter_02/sensor.py",
        "chapter_02/raw_data.py",
        "chapter_02/capture_ch02.py",
        "chapter_02/analyze_ch02.py",
        "chapter_02/run_lab_l02.py",
    ],
    "ch03": [
        "chapter_03/isp.py",
        "chapter_03/capture_ch03.py",
        "chapter_03/analyze_ch03.py",
        "chapter_03/run_lab_l03.py",
    ],
    "ch04": [
        "chapter_04/autofocus.py",
        "chapter_04/control.py",
        "chapter_04/capture_ch04.py",
        "chapter_04/analyze_ch04.py",
        "chapter_04/run_lab_l04.py",
    ],
    "ch05": [
        "chapter_05/ae_control.py",
        "chapter_05/capture_ch05.py",
        "chapter_05/analyze_ch05.py",
        "chapter_05/run_lab_l05.py",
        "chapter_04/control.py",
    ],
    "ch06": ["chapter_06/color.py"],
    "ch07": ["chapter_07/evaluation.py"],
    "ch08": [
        "chapter_08/hdr.py",
        "chapter_08/registration.py",
        "chapter_08/motion.py",
    ],
    "ch09": [
        "chapter_09/burst.py",
        "chapter_08/registration.py",
        "chapter_08/motion.py",
    ],
    "ch10": [
        "chapter_10/depth.py",
        "chapter_08/registration.py",
        "chapter_18/data_pack.py",
    ],
    "ch11": ["chapter_11/portrait.py"],
    "ch12": [
        "chapter_12/video.py",
        "chapter_08/registration.py",
        "chapter_08/motion.py",
    ],
    "ch13": [
        "chapter_13/sr.py",
        "chapter_14/learning.py",
        "chapter_18/data_pack.py",
    ],
    "ch14": [
        "chapter_14/learning.py",
        "chapter_03/isp.py",
        "chapter_02/raw_data.py",
    ],
    "ch15": ["chapter_15/replay.py", "projects/project_systems.py"],
    "ch16": ["chapter_15/replay.py", "common/android_app/"],
    "ch17": [
        "chapter_17/deployment.py",
        "chapter_17/native_conversion.py",
        "chapter_17/native_backend.cpp",
    ],
    "ch18": [
        "chapter_18/data_pack.py",
        "chapter_07/evaluation.py",
        "projects/project_core.py",
        "projects/project_systems.py",
    ],
}

PROJECT_MODULES: dict[str, list[str]] = {
    "P01": [
        "chapter_02/raw_data.py",
        "chapter_02/sensor.py",
        "chapter_03/isp.py",
        "chapter_06/color.py",
        "chapter_07/evaluation.py",
    ],
    "P02": [
        "chapter_08/hdr.py",
        "chapter_09/burst.py",
        "chapter_08/registration.py",
        "chapter_08/motion.py",
        "projects/project_core.py",
    ],
    "P03": [
        "chapter_15/replay.py",
        "chapter_17/deployment.py",
        "chapter_17/native_conversion.py",
        "chapter_17/native_backend.cpp",
        "projects/project_systems.py",
        "common/android_app/",
    ],
    "P04": [
        "chapter_13/sr.py",
        "chapter_14/learning.py",
        "chapter_07/evaluation.py",
        "chapter_18/data_pack.py",
    ],
}
