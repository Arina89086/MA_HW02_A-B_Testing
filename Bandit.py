"""
  Run this file at first, in order to see what is it printng. Instead of the print() use the respective log level
"""
############################### LOGGER
from abc import ABC, abstractmethod
from loguru import logger
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt




class Bandit(ABC):
    ##==== DO NOT REMOVE ANYTHING FROM THIS CLASS ====##

    @abstractmethod
    def __init__(self, p):
        pass

    @abstractmethod
    def __repr__(self):
        pass

    @abstractmethod
    def pull(self):
        pass

    @abstractmethod
    def update(self):
        pass

    @abstractmethod
    def experiment(self):
        pass

    @abstractmethod
    def report(self):
        # store data in csv
        # print average reward (use f strings to make it informative)
        # print average regret (use f strings to make it informative)
        pass

#--------------------------------------#


class Visualization():

    def plot1(self, bandit_obj):
        """Visualize performance of each bandit over time."""
        rewards = np.array(bandit_obj.rewards)
        cumulative_rewards = np.cumsum(rewards)
        plt.figure(figsize=(12, 5))

        # Linear scale
        plt.subplot(1, 2, 1)
        plt.plot(cumulative_rewards, label='Cumulative Reward')
        plt.title(f'{bandit_obj.algorithm_name} - Linear Scale')
        plt.xlabel('Trials')
        plt.ylabel('Cumulative Reward')
        plt.legend()

        # Log scale
        plt.subplot(1, 2, 2)
        plt.plot(cumulative_rewards, label='Cumulative Reward')
        plt.yscale('log')
        plt.title(f'{bandit_obj.algorithm_name} - Log Scale')
        plt.xlabel('Trials')
        plt.ylabel('Cumulative Reward (log)')
        plt.legend()

        plt.tight_layout()
        plt.savefig("learning_curve.png")
        plt.show()

    def plot2(self, eg_obj, ts_obj):
        """Compare cumulative rewards and regrets between algorithms."""

        eg_cum_rewards = np.cumsum(eg_obj.rewards)
        ts_cum_rewards = np.cumsum(ts_obj.rewards)
        eg_cum_regrets = np.cumsum(eg_obj.regrets)
        ts_cum_regrets = np.cumsum(ts_obj.regrets)

        plt.figure(figsize=(12, 5))

        # Compare cumulative rewards
        plt.subplot(1, 2, 1)
        plt.plot(eg_cum_rewards, label='Epsilon-Greedy')
        plt.plot(ts_cum_rewards, label='Thompson Sampling')
        plt.title('Cumulative Rewards Comparison')
        plt.xlabel('Trials')
        plt.ylabel('Cumulative Reward')
        plt.legend()"""
  Run this file at first, in order to see what is it printng. Instead of the print() use the respective log level
"""
############################### LOGGER
from abc import ABC, abstractmethod
from loguru import logger
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt




class Bandit(ABC):
    ##==== DO NOT REMOVE ANYTHING FROM THIS CLASS ====##

    @abstractmethod
    def __init__(self, p):
        pass

    @abstractmethod
    def __repr__(self):
        pass

    @abstractmethod
    def pull(self):
        pass

    @abstractmethod
    def update(self):
        pass

    @abstractmethod
    def experiment(self):
        pass

    @abstractmethod
    def report(self):
        # store data in csv
        # print average reward (use f strings to make it informative)
        # print average regret (use f strings to make it informative)
        pass

#--------------------------------------#


class Visualization():

    def plot1(self, bandit_obj):
        """Visualize performance of each bandit over time."""
        rewards = np.array(bandit_obj.rewards)
        cumulative_rewards = np.cumsum(rewards)
        plt.figure(figsize=(12, 5))

        # Linear scale
        plt.subplot(1, 2, 1)
        plt.plot(cumulative_rewards, label='Cumulative Reward')
        plt.title(f'{bandit_obj.algorithm_name} - Linear Scale')
        plt.xlabel('Trials')
        plt.ylabel('Cumulative Reward')
        plt.legend()

        # Log scale
        plt.subplot(1, 2, 2)
        plt.plot(cumulative_rewards, label='Cumulative Reward')
        plt.yscale('log')
        plt.title(f'{bandit_obj.algorithm_name} - Log Scale')
        plt.xlabel('Trials')
        plt.ylabel('Cumulative Reward (log)')
        plt.legend()

        plt.tight_layout()
        plt.savefig("learning_curve.png")
        plt.show()

    def plot2(self, eg_obj, ts_obj):
        """Compare cumulative rewards and regrets between algorithms."""

        eg_cum_rewards = np.cumsum(eg_obj.rewards)
        ts_cum_rewards = np.cumsum(ts_obj.rewards)
        eg_cum_regrets = np.cumsum(eg_obj.regrets)
        ts_cum_regrets = np.cumsum(ts_obj.regrets)

        plt.figure(figsize=(12, 5))

        # Compare cumulative rewards
        plt.subplot(1, 2, 1)
        plt.plot(eg_cum_rewards, label='Epsilon-Greedy')
        plt.plot(ts_cum_rewards, label='Thompson Sampling')
        plt.title('Cumulative Rewards Comparison')
        plt.xlabel('Trials')
        plt.ylabel('Cumulative Reward')
        plt.legend()

        # Compare cumulative regrets
        plt.subplot(1, 2, 2)
        plt.plot(eg_cum_regrets, label='Epsilon-Greedy')
        plt.plot(ts_cum_regrets, label='Thompson Sampling')
        plt.title('Cumulative Regrets Comparison')
        plt.xlabel('Trials')
        plt.ylabel('Cumulative Regret')
        plt.legend()

        plt.tight_layout()
        plt.savefig("comparison_plot.png")
        plt.show()


#--------------------------------------#
class EpsilonGreedy(Bandit):
    def __init__(self, p, epsilon=0.1):
        self.p = p  # true probabilities or rewards of bandits
        self.n_bandits = len(p)
        self.epsilon = epsilon
        self.counts = np.zeros(self.n_bandits)
        self.values = np.zeros(self.n_bandits)
        self.rewards = []
        self.regrets = []
        self.algorithm_name = "EpsilonGreedy"

    def __repr__(self):
        return f"EpsilonGreedy(epsilon={self.epsilon})"

    def pull(self, i):
        """Simulate pulling arm i."""
        reward = np.random.randn() + self.p[i]  # add random noise to reward
        return reward

    def update(self, i, reward):
        """Update value estimate for bandit i."""
        self.counts[i] += 1
        n = self.counts[i]
        value = self.values[i]
        # incremental update of mean
        self.values[i] = value + (1/n) * (reward - value)

    def experiment(self, n_trials=20000):
        best_reward = max(self.p)  # for regret calculation

        for t in range(1, n_trials + 1):
            # decay epsilon by 1/t
            eps = 1 / t

            # decide whether to explore or exploit
            if random.random() < eps:
                i = random.randint(0, self.n_bandits - 1)  # explore
            else:
                i = np.argmax(self.values)  # exploit

            reward = self.pull(i)
            self.update(i, reward)
            self.rewards.append(reward)
            regret = best_reward - self.p[i]
            self.regrets.append(regret)

    def report(self, filename="rewards.csv"):
        # create DataFrame
        df = pd.DataFrame({
            "Bandit": np.repeat(range(self.n_bandits), len(self.rewards) // self.n_bandits),
            "Reward": self.rewards,
            "Algorithm": self.algorithm_name
        })
        df.to_csv(filename, index=False)

        cumulative_reward = np.sum(self.rewards)
        cumulative_regret = np.sum(self.regrets)

        print(f"[{self.algorithm_name}] Cumulative Reward: {cumulative_reward:.2f}")
        print(f"[{self.algorithm_name}] Cumulative Regret: {cumulative_regret:.2f}")


#--------------------------------------#
class ThompsonSampling(Bandit):
    def __init__(self, p):
        self.p = p
        self.n_bandits = len(p)
        self.successes = np.zeros(self.n_bandits)
        self.failures = np.zeros(self.n_bandits)
        self.rewards = []
        self.regrets = []
        self.algorithm_name = "ThompsonSampling"

    def __repr__(self):
        return f"ThompsonSampling()"

    def pull(self, i):
        """Simulate pulling arm i."""
        reward = np.random.randn() + self.p[i]
        return reward

    def update(self, i, reward):
        """Update success/failure counts."""
        if reward > 0:
            self.successes[i] += 1
        else:
            self.failures[i] += 1

    def experiment(self, n_trials=20000):
        best_reward = max(self.p)  # for regret calculation

        for t in range(n_trials):
            # sample from Beta distribution for each bandit
            theta = [np.random.beta(self.successes[i] + 1, self.failures[i] + 1)
                     for i in range(self.n_bandits)]
            i = np.argmax(theta)  # choose bandit with highest sampled theta
            reward = self.pull(i)
            self.update(i, reward)
            self.rewards.append(reward)
            regret = best_reward - self.p[i]
            self.regrets.append(regret)

    def report(self, filename="rewards.csv"):
        df = pd.DataFrame({
            "Bandit": np.repeat(range(self.n_bandits), len(self.rewards) // self.n_bandits),
            "Reward": self.rewards,
            "Algorithm": self.algorithm_name
        })
        df.to_csv(filename, index=False)

        cumulative_reward = np.sum(self.rewards)
        cumulative_regret = np.sum(self.regrets)

        print(f"[{self.algorithm_name}] Cumulative Reward: {cumulative_reward:.2f}")
        print(f"[{self.algorithm_name}] Cumulative Regret: {cumulative_regret:.2f}")




def comparison():
    # think of a way to compare the performances of the two algorithms VISUALLY and
    pass

if __name__=='__main__':
    Bandit_Reward = [1, 2, 3, 4]
    NumberOfTrials = 20000

    # Create algorithm instances
    eg = EpsilonGreedy(Bandit_Reward)
    ts = ThompsonSampling(Bandit_Reward)

    # Run experiments
    print("Running Epsilon-Greedy...")
    eg.experiment(NumberOfTrials)
    print("Running Thompson Sampling...")
    ts.experiment(NumberOfTrials)

    # Report results
    eg.report("eg_rewards.csv")
    ts.report("ts_rewards.csv")

    # Visualize
    viz = Visualization()
    viz.plot1(eg)  # learning curve for Epsilon-Greedy
    viz.plot1(ts)  # learning curve for Thompson Sampling
    viz.plot2(eg, ts)  # comparison plots


    logger.debug("debug message")
    logger.info("info message")
    logger.warning("warning message")
    logger.error("error message")
    logger.critical("critical message")


        # Compare cumulative regrets
        plt.subplot(1, 2, 2)
        plt.plot(eg_cum_regrets, label='Epsilon-Greedy')
        plt.plot(ts_cum_regrets, label='Thompson Sampling')
        plt.title('Cumulative Regrets Comparison')
        plt.xlabel('Trials')
        plt.ylabel('Cumulative Regret')
        plt.legend()

        plt.tight_layout()
        plt.savefig("comparison_plot.png")
        plt.show()


#--------------------------------------#
class EpsilonGreedy(Bandit):
    def __init__(self, p, epsilon=0.1):
        self.p = p  # true probabilities or rewards of bandits
        self.n_bandits = len(p)
        self.epsilon = epsilon
        self.counts = np.zeros(self.n_bandits)
        self.values = np.zeros(self.n_bandits)
        self.rewards = []
        self.regrets = []
        self.algorithm_name = "EpsilonGreedy"

    def __repr__(self):
        return f"EpsilonGreedy(epsilon={self.epsilon})"

    def pull(self, i):
        """Simulate pulling arm i."""
        reward = np.random.randn() + self.p[i]  # add random noise to reward
        return reward

    def update(self, i, reward):
        """Update value estimate for bandit i."""
        self.counts[i] += 1
        n = self.counts[i]
        value = self.values[i]
        # incremental update of mean
        self.values[i] = value + (1/n) * (reward - value)

    def experiment(self, n_trials=20000):
        best_reward = max(self.p)  # for regret calculation

        for t in range(1, n_trials + 1):
            # decay epsilon by 1/t
            eps = 1 / t

            # decide whether to explore or exploit
            if random.random() < eps:
                i = random.randint(0, self.n_bandits - 1)  # explore
            else:
                i = np.argmax(self.values)  # exploit

            reward = self.pull(i)
            self.update(i, reward)
            self.rewards.append(reward)
            regret = best_reward - self.p[i]
            self.regrets.append(regret)

    def report(self, filename="rewards.csv"):
        # create DataFrame
        df = pd.DataFrame({
            "Bandit": np.repeat(range(self.n_bandits), len(self.rewards) // self.n_bandits),
            "Reward": self.rewards,
            "Algorithm": self.algorithm_name
        })
        df.to_csv(filename, index=False)

        cumulative_reward = np.sum(self.rewards)
        cumulative_regret = np.sum(self.regrets)

        print(f"[{self.algorithm_name}] Cumulative Reward: {cumulative_reward:.2f}")
        print(f"[{self.algorithm_name}] Cumulative Regret: {cumulative_regret:.2f}")


#--------------------------------------#
class ThompsonSampling(Bandit):
    def __init__(self, p):
        self.p = p
        self.n_bandits = len(p)
        self.successes = np.zeros(self.n_bandits)
        self.failures = np.zeros(self.n_bandits)
        self.rewards = []
        self.regrets = []
        self.algorithm_name = "ThompsonSampling"

    def __repr__(self):
        return f"ThompsonSampling()"

    def pull(self, i):
        """Simulate pulling arm i."""
        reward = np.random.randn() + self.p[i]
        return reward

    def update(self, i, reward):
        """Update success/failure counts."""
        if reward > 0:
            self.successes[i] += 1
        else:
            self.failures[i] += 1

    def experiment(self, n_trials=20000):
        best_reward = max(self.p)  # for regret calculation

        for t in range(n_trials):
            # sample from Beta distribution for each bandit
            theta = [np.random.beta(self.successes[i] + 1, self.failures[i] + 1)
                     for i in range(self.n_bandits)]
            i = np.argmax(theta)  # choose bandit with highest sampled theta
            reward = self.pull(i)
            self.update(i, reward)
            self.rewards.append(reward)
            regret = best_reward - self.p[i]
            self.regrets.append(regret)

    def report(self, filename="rewards.csv"):
        df = pd.DataFrame({
            "Bandit": np.repeat(range(self.n_bandits), len(self.rewards) // self.n_bandits),
            "Reward": self.rewards,
            "Algorithm": self.algorithm_name
        })
        df.to_csv(filename, index=False)

        cumulative_reward = np.sum(self.rewards)
        cumulative_regret = np.sum(self.regrets)

        print(f"[{self.algorithm_name}] Cumulative Reward: {cumulative_reward:.2f}")
        print(f"[{self.algorithm_name}] Cumulative Regret: {cumulative_regret:.2f}")




def comparison():
    # think of a way to compare the performances of the two algorithms VISUALLY and 
    pass

if __name__=='__main__':
    Bandit_Reward = [1, 2, 3, 4]
    NumberOfTrials = 20000

    # Create algorithm instances
    eg = EpsilonGreedy(Bandit_Reward)
    ts = ThompsonSampling(Bandit_Reward)

    # Run experiments
    print("Running Epsilon-Greedy...")
    eg.experiment(NumberOfTrials)
    print("Running Thompson Sampling...")
    ts.experiment(NumberOfTrials)

    # Report results
    eg.report("eg_rewards.csv")
    ts.report("ts_rewards.csv")

    # Visualize
    viz = Visualization()
    viz.plot1(eg)  # learning curve for Epsilon-Greedy
    viz.plot1(ts)  # learning curve for Thompson Sampling
    viz.plot2(eg, ts)  # comparison plots

   
    logger.debug("debug message")
    logger.info("info message")
    logger.warning("warning message")
    logger.error("error message")
    logger.critical("critical message")
