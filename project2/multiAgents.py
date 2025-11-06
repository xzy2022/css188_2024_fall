# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        设计一个更好的评估函数。

        该评估函数接收当前和提议的后续GameState，并返回一个数字，其中数字越大越好。
        """
        # 从GameState中提取有用信息
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]
        currentPos = currentGameState.getPacmanPosition()

        # 初始化评估分数为基础分数
        score = successorGameState.getScore()

        # 获取食物信息
        foodList = newFood.asList()
        currentFoodList = currentGameState.getFood().asList()

        # 计算到最近食物的距离 - 距离越近越好，所以用负值
        if foodList:
            minFoodDistance = min([manhattanDistance(newPos, food) for food in foodList])
            # 距离食物越近，奖励越大 (用负距离)
            score += 10.0 / (minFoodDistance + 1)
        else:
            # 如果没有食物了，给予大奖励（赢得游戏）
            score += 1000

        # 计算吃掉食物的奖励
        score += 10 * (len(currentFoodList) - len(foodList))

        # 计算鬼魂的影响
        ghostPenalty = 0
        ghostReward = 0

        for i, ghostState in enumerate(newGhostStates):
            ghostPos = ghostState.getPosition()
            ghostDistance = manhattanDistance(newPos, ghostPos)

            # 如果鬼魂害怕，我们可以追逐它（奖励）
            if newScaredTimes[i] > 0:
                # 鬼魂害怕时，距离越近奖励越大
                ghostReward += 200.0 / (ghostDistance + 1)
                # 如果能在这个位置吃到鬼魂，给予额外奖励
                if ghostDistance == 0:
                    ghostReward += 500
            else:
                # 如果鬼魂不害怕，距离太近会有惩罚
                if ghostDistance <= 1:
                    # 距离鬼魂太近（1格内），给予巨大惩罚
                    ghostPenalty += 1000
                elif ghostDistance <= 3:
                    # 距离鬼魂较近（2-3格），给予一定惩罚
                    ghostPenalty += 100.0 / (ghostDistance + 1)

        score += ghostReward - ghostPenalty

        # 计算到能量豆的距离和奖励
        capsules = successorGameState.getCapsules()
        currentCapsules = currentGameState.getCapsules()

        # 如果吃到能量豆，给予奖励
        score += 50 * (len(currentCapsules) - len(capsules))

        # 计算到最近能量豆的距离
        if capsules:
            minCapsuleDistance = min([manhattanDistance(newPos, capsule) for capsule in capsules])
            # 距离能量豆越近奖励越大
            score += 5.0 / (minCapsuleDistance + 1)

        # 避免停止不动（除非有必要）
        if action == Directions.STOP:
            score -= 5

        # 考虑剩余食物数量 - 食物越少越好
        score -= 1 * len(foodList)

        # 考虑剩余能量豆数量 - 能量豆越少越好
        score -= 2 * len(capsules)

        return score

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>
    """
    "*** YOUR CODE HERE ***"
    util.raiseNotDefined()

# Abbreviation
better = betterEvaluationFunction
