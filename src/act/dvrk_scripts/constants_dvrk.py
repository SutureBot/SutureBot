import pathlib
import numpy as np
import os

"""
Directions: set task name, action mode (e.g. hybrid, ego, etc), and the correct normalization params (usually just mean/std).
Make sure action mode is exactly what you want!
"""

### Task parameters
DATA_DIR = os.getenv("PATH_TO_DATASET")
TASK_CONFIGS = {
    'suturing':{
        'dataset_dir': DATA_DIR,
        'goal_condition_style': 'dot',
        'num_episodes': 1878,
        'num_episodes_val': 12,
        'tissue_samples_ids': [1, 2, 3, 4, 5, 6, 7, 8, 9],
        'tissue_samples_ids_val': [10],
        'camera_file_suffixes':  ["_left.jpg", "_psm2.jpg", "_psm1.jpg"],
        'episode_len': 500, # not to be confused with number of demos
        'action_mode': ['hybrid',
        {'mean': np.array([fill_in_value]),
        'std': np.array([fill_in_value]) }],
        'norm_scheme': 'std',
        'save_frequency': 50,
        'camera_names': ['left', 'left_wrist', 'right_wrist'],
        },
    
}

