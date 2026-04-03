import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/lab/llm_ws/physical_ai_demo-franka_python/install/franka_skill_server'
