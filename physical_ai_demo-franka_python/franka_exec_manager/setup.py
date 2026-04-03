import os
from glob import glob
from setuptools import setup, find_packages


package_name = 'franka_exec_manager'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/franka_llm_exec.launch.py']),
        ('share/' + package_name + '/launch', ['launch/franka_simple_exec.launch.py'],),
        ('share/' + package_name + '/launch', ['launch/franka_depthfp_exec.launch.py'],),
        ('share/' + package_name + '/launch', ['launch/franka_auto_exec.launch.py'],),
        ('share/' + package_name + '/launch', ['launch/franka_dual.launch.py'],),
        ('share/' + package_name + '/config', ['config/params.yaml'],),
        ('share/' + package_name + '/config', ['config/dual_params.yaml'],),
        (os.path.join('share', package_name, 'web_ui'), glob('web_ui/*')),
    ],
    install_requires=['setuptools', 'requests'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@todo.todo',
    description='Exec manager: LLM plan -> ROS2 actions',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'franka_exec_manager = franka_exec_manager.exec_manager:main',
            'position_exec = franka_exec_manager.00_position:main',
            'franka_simple_exec = franka_exec_manager.01_simple_pick_place:main',
            'llm_franka_exec = franka_exec_manager.02_llm_pick_place:main',
            'franka_depthfp_exec = franka_exec_manager.03_depthfp_pick_place:main',
            'dual_franka_exec = franka_exec_manager.04_dual_pick_place:main',
            'franka_auto_exec = franka_exec_manager.05_auto_pick_place:main',
        
        ],
    },
)
