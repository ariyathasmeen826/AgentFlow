from new_small_maze import Maze
from QTables import *
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')   # ensures graph shows

STATE0 = "RAW"
CURRENTSTATE = STATE0


def update():
    reward_list = []

    for episode in range(5):
        observation1, observation2, observation3 = env.resetRobot()

        total_reward1 = 0
        total_reward2 = 0
        total_reward3 = 0

        while True:
            env.render()

            # Robot 1
            action1 = RL1.choose_action(str(observation1), 1)
            observation1_, reward1, done1 = env.step1(action1)
            RL1.learn(str(observation1), action1, reward1, str(observation1_), 0.1, 0.9)
            observation1 = observation1_
            total_reward1 += reward1

            # Robot 2
            action2 = RL2.choose_action(str(observation2), 1)
            observation2_, reward2, done2 = env.step2(action2)
            RL2.learn(str(observation2), action2, reward2, str(observation2_), 0.1, 0.9)
            observation2 = observation2_
            total_reward2 += reward2

            # Robot 3
            action3 = RL3.choose_action(str(observation3), 1)
            observation3_, reward3, done3 = env.step3(action3)
            RL3.learn(str(observation3), action3, reward3, str(observation3_), 0.1, 0.9)
            observation3 = observation3_
            total_reward3 += reward3

            # Episode end
            if done1 != 'nothing' and done2 != 'nothing' and done3 != 'nothing':
                print(f"Robot1: {total_reward1} ; Robot2: {total_reward2} ; Robot3: {total_reward3}")
                reward_list.append(total_reward1 + total_reward2 + total_reward3)
                break

    print("✅ Training Finished")

    # 🔥 FIX: close GUI then show graph
    env.after(100, lambda: finish_training(reward_list))


def finish_training(reward_list):
    env.destroy()   # stop GUI
    plot_graph(reward_list)


def plot_graph(rewards):
    plt.plot(rewards)
    plt.title("Q-Learning Reward Graph")
    plt.xlabel("Episodes")
    plt.ylabel("Total Reward")
    plt.grid()
    plt.show()


# MAIN
if __name__ == "__main__":
    env = Maze()

    RL1 = QLearningTable1(actions=list(range(env.n_actions)), state=CURRENTSTATE)
    RL2 = QLearningTable2(actions=list(range(env.n_actions)), state=CURRENTSTATE)
    RL3 = QLearningTable3(actions=list(range(env.n_actions)), state=CURRENTSTATE)

    env.after(100, update)
    env.mainloop()