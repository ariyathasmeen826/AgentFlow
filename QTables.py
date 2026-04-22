import pandas as pd
import numpy as np
import pickle
import os
from RLBrain import RLBrain


def load_qtable(filename, actions):
    filepath = RLBrain.FILEPATH + filename

    try:
        with open(filepath, 'rb') as f:
            print(f"✅ Loaded {filename}")
            return pickle.load(f)
    except Exception as e:
        print(f"⚠️ Failed to load {filename}: {e}")
        print("👉 Creating new Q-table")
        return pd.DataFrame(columns=actions, dtype=np.float64)


class QLearningTable1(RLBrain):
    def __init__(self, actions, state):
        super().__init__(actions)

        if state == "MAP":
            self.q_table = load_qtable('q_table1.txt', actions)
        elif state == "PATH":
            self.q_table = load_qtable('path_qtable1.txt', actions)


class QLearningTable2(QLearningTable1):
    pass


class QLearningTable3(QLearningTable1):
    pass


class ReturnQLearningTable1(QLearningTable1):
    pass


class ReturnQLearningTable2(QLearningTable1):
    pass


class ReturnQLearningTable3(QLearningTable1):
    pass