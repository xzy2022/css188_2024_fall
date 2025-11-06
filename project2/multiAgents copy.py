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
        chosenIndex = random.choice(bestIndices)  # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        设计一个更好的评估函数。

        该评估函数接收当前和提议的后续GameState，并返回一个数字，其中数字越大越好。
        """
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        score = successorGameState.getScore()

        foodList = newFood.asList()
        currentFoodList = currentGameState.getFood().asList()

        if foodList:
            minFoodDistance = min(manhattanDistance(newPos, food) for food in foodList)
            score += 10.0 / (minFoodDistance + 1)
        else:
            score += 1000

        score += 10 * (len(currentFoodList) - len(foodList))

        ghostPenalty = 0
        ghostReward = 0

        for i, ghostState in enumerate(newGhostStates):
            ghostPos = ghostState.getPosition()
            ghostDistance = manhattanDistance(newPos, ghostPos)

            if newScaredTimes[i] > 0:
                ghostReward += 200.0 / (ghostDistance + 1)
                if ghostDistance == 0:
                    ghostReward += 500
            else:
                if ghostDistance <= 1:
                    ghostPenalty += 1000
                elif ghostDistance <= 3:
                    ghostPenalty += 100.0 / (ghostDistance + 1)

        score += ghostReward - ghostPenalty

        capsules = successorGameState.getCapsules()
        currentCapsules = currentGameState.getCapsules()

        score += 50 * (len(currentCapsules) - len(capsules))

        if capsules:
            minCapsuleDistance = min(manhattanDistance(newPos, capsule) for capsule in capsules)
            score += 5.0 / (minCapsuleDistance + 1)

        if action == Directions.STOP:
            score -= 5

        score -= 1 * len(foodList)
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

    def __init__(self, evalFn='scoreEvaluationFunction', depth='2'):
        self.index = 0  # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)


class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        从当前gameState使用self.depth和self.evaluationFunction返回minimax动作。
        """
        numAgents = gameState.getNumAgents()
        legalActions = gameState.getLegalActions(0)

        if not legalActions:
            return Directions.STOP

        bestAction, bestValue = None, float('-inf')
        for action in legalActions:
            successor = gameState.generateSuccessor(0, action)
            value = self._minimax(successor, 1, 0, numAgents)
            if value > bestValue:
                bestValue, bestAction = value, action

        return bestAction

    def _minimax(self, gameState: GameState, agentIndex: int, pacmanDepth: int, numAgents: int):
        """
        递归求解Minimax值（中文注释说明思路）：
        - pacmanDepth 统计已经完成的 Pacman 行动次数；
        - agentIndex 表示当前轮到的智能体（0 为 Pacman，其余为 ghost）。
        """
        # 终止条件：胜负局面或达到预设深度
        if gameState.isWin() or gameState.isLose() or pacmanDepth == self.depth:
            return self.evaluationFunction(gameState)

        legalActions = gameState.getLegalActions(agentIndex)
        if not legalActions:
            return self.evaluationFunction(gameState)

        nextAgent = (agentIndex + 1) % numAgents
        nextDepth = pacmanDepth + 1 if nextAgent == 0 else pacmanDepth

        if agentIndex == 0:  # Pacman 是最大层
            value = float('-inf')
            for action in legalActions:
                successor = gameState.generateSuccessor(agentIndex, action)
                value = max(value, self._minimax(successor, nextAgent, nextDepth, numAgents))
            return value

        value = float('inf')  # Ghost 是最小层
        for action in legalActions:
            successor = gameState.generateSuccessor(agentIndex, action)
            value = min(value, self._minimax(successor, nextAgent, nextDepth, numAgents))
        return value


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

