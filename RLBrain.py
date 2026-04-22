import numpy as np
import pandas as pd
import os

class RLBrain:
    FILEPATH = os.path.dirname(os.path.abspath(__file__)) + os.sep

    def __init__(self, actions):
        self.actions = actions
        self.q_table = pd.DataFrame(columns=self.actions, dtype=np.float64)

    def choose_action(self, observation, epsilon):
        self.check_state_exist(observation)

        if np.random.uniform() < epsilon:
            state_action = self.q_table.loc[observation, :]
            action = np.random.choice(
                state_action[state_action == np.max(state_action)].index
            )
        else:
            action = np.random.choice(self.actions)

        return action

    def learn(self, s, a, r, s_, alpha, gamma):
        self.check_state_exist(s_)

        q_predict = self.q_table.loc[s, a]

        if s_ != 'terminal':
            q_target = r + gamma * self.q_table.loc[s_, :].max()
        else:
            q_target = r

        self.q_table.loc[s, a] += alpha * (q_target - q_predict)

    def check_state_exist(self, state):
        if state not in self.q_table.index:
            new_row = pd.Series([0]*len(self.actions), index=self.q_table.columns, name=state)
            self.q_table = pd.concat([self.q_table, new_row.to_frame().T])