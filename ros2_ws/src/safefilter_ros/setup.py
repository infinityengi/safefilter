from setuptools import setup

setup(
    name="safefilter_ros",
    version="0.1.0",
    packages=["safefilter_ros"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/safefilter_ros"]),
        ("share/safefilter_ros", ["package.xml"]),
        ("share/safefilter_ros/config", ["config/params.yaml"]),
        (
            "share/safefilter_ros/launch",
            ["launch/safefilter.launch.py", "launch/tb3_trial.launch.py"],
        ),
    ],
    install_requires=["setuptools", "safefilter"],
    tests_require=["pytest"],
    zip_safe=True,
    maintainer="Om Prakash Sahu",
    maintainer_email="op.rksahu@gmail.com",
    description="ROS 2 adapter for the differential-drive predictive safety filter.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "safefilter_node = safefilter_ros.safefilter_node:main",
            "delay_injector = safefilter_ros.delay_injector:main",
        ]
    },
)
