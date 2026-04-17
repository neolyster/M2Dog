import torch
import os
import logging # 确保导入 logging
import numpy as np # 可能需要导入 numpy
import matplotlib.pyplot as plt # 导入绘图库
import torch.nn.functional as F
import torch.nn as nn
import random
import torch
import time

ADVANCED_SEGMENTS_DEF = [
    {
        "name": "lap1_forward",
        "t_start": "20251222214201",
        "t_end":   "20251222214248",
        "type": "forward",
    },
    {
        "name": "lap1_return",
        "t_start": "20251222214305",
        "t_end":   "20251222214354",
        "type": "return",
    },
    {
        "name": "lap2_forward",
        "t_start": "20251222214408",
        "t_end":   "20251222214456",
        "type": "forward",
    },
    {
        "name": "lap2_return",
        "t_start": "20251222214512",
        "t_end":   "20251222214555",
        "type": "return",
    },
]

