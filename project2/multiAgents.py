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
        从当前gameState使用self.depth和self.evaluationFunction返回minimax动作。

        实现递归的Minimax算法：
        1. Pacman是max层（agentIndex=0）
        2. 每个ghost是min层（agentIndex>=1）
        3. 递归深度self.depth表示完整的Pacman+所有ghosts动作序列
        """
        # 获取Pacman的所有合法动作
        legalActions = gameState.getLegalActions(0)

        # 如果只有一个动作（比如停止），直接返回
        if len(legalActions) == 1:
            return legalActions[0]

        # 对每个动作递归计算minimax值，选择最大值对应的动作
        bestAction = None
        bestValue = float('-inf')

        for action in legalActions:
            # 生成Pacman执行此动作后的状态
            successorState = gameState.generateSuccessor(0, action)
            # 从第1个ghost（agentIndex=1）开始递归，深度为1
            value = self.minimax(successorState, 1, 1)

            # 选择最大值
            if value > bestValue:
                bestValue = value
                bestAction = action

        return bestAction

    def minimax(self, gameState: GameState, agentIndex: int, currentDepth: int):
        """
        递归minimax函数

        参数：
        gameState: 当前游戏状态
        agentIndex: 当前要执行的智能体索引（0=Pacman, 1+=ghosts）
        currentDepth: 当前递归深度

        返回：当前状态的minimax值
        """
        # 终止条件检查
        if gameState.isWin() or gameState.isLose() or currentDepth > self.depth:
            return self.evaluationFunction(gameState)

        # 获取当前智能体的所有合法动作
        legalActions = gameState.getLegalActions(agentIndex)

        # 如果没有合法动作，返回评估函数值
        if not legalActions:
            return self.evaluationFunction(gameState)

        # 计算下一个智能体的索引
        numAgents = gameState.getNumAgents()
        nextAgentIndex = (agentIndex + 1) % numAgents

        # 判断下一层的深度
        nextDepth = currentDepth
        # 如果完成了一个完整轮次（Pacman + 所有ghosts），深度加1
        if nextAgentIndex == 0:
            nextDepth += 1

        # 根据智能体类型进行max或min计算
        if agentIndex == 0:  # Pacman是max层
            maxValue = float('-inf')
            for action in legalActions:
                successorState = gameState.generateSuccessor(agentIndex, action)
                value = self.minimax(successorState, nextAgentIndex, nextDepth)
                maxValue = max(maxValue, value)
            return maxValue
        else:  # Ghost是min层
            minValue = float('inf')
            for action in legalActions:
                successorState = gameState.generateSuccessor(agentIndex, action)
                value = self.minimax(successorState, nextAgentIndex, nextDepth)
                minValue = min(minValue, value)
            return minValue

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        # util.raiseNotDefined()
        
        numAgents = gameState.getNumAgents()
        legalActions = gameState.getLegalActions(0)

        if not legalActions:
            return Directions.STOP

        # 中文注释：根节点是Pacman的极大层，维护alpha/beta并按顺序展开后继，不允许重排
        alpha, beta = float("-inf"), float("inf")
        bestAction, bestValue = None, float("-inf")

        for action in legalActions:
            successor = gameState.generateSuccessor(0, action)
            value = self._alphabeta(successor, 1, 0, numAgents, alpha, beta)
            if value > bestValue:
                bestValue, bestAction = value, action
            alpha = max(alpha, bestValue)

        return bestAction

    def _alphabeta(
        self,
        gameState: GameState,
        agentIndex: int,
        pacmanDepth: int,
        numAgents: int,
        alpha: float,
        beta: float,
    ):
        """
        Alpha-Beta递归：
        - 与Minimax相同的层次结构，pacmanDepth统计Pacman已行动的回合数
        - alpha记录当前已知的最大下界，beta记录最小上界
        """
        if gameState.isWin() or gameState.isLose() or pacmanDepth == self.depth:
            return self.evaluationFunction(gameState)

        legalActions = gameState.getLegalActions(agentIndex)
        if not legalActions:
            return self.evaluationFunction(gameState)

        nextAgent = (agentIndex + 1) % numAgents
        nextDepth = pacmanDepth + 1 if nextAgent == 0 else pacmanDepth

        if agentIndex == 0:
            value = float("-inf")
            for action in legalActions:
                successor = gameState.generateSuccessor(agentIndex, action)
                value = max(
                    value,
                    self._alphabeta(successor, nextAgent, nextDepth, numAgents, alpha, beta),
                )
                if value > beta:  # 中文注释：严格大于beta才剪枝，避免在相等时提前剪掉
                    return value
                alpha = max(alpha, value)
            return value

        value = float("inf")
        for action in legalActions:
            successor = gameState.generateSuccessor(agentIndex, action)
            value = min(
                value,
                self._alphabeta(successor, nextAgent, nextDepth, numAgents, alpha, beta),
            )
            if value < alpha:  # 中文注释：严格小于alpha才剪枝
                return value
            beta = min(beta, value)
        return value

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
        numAgents = gameState.getNumAgents()
        legalActions = gameState.getLegalActions(0)

        if not legalActions:
            return Directions.STOP

        bestAction, bestValue = None, float("-inf")
        for action in legalActions:
            successor = gameState.generateSuccessor(0, action)
            value = self._expectimax(successor, 1, 0, numAgents)
            if value > bestValue:
                bestValue, bestAction = value, action

        return bestAction

    def _expectimax(
        self,
        gameState: GameState,
        agentIndex: int,
        pacmanDepth: int,
        numAgents: int,
    ):
        """
        Expectimax递归：
        - Pacman层取最大值；
        - Ghost层取期望值（均匀随机），此处用中文注释说明概率模型。
        """
        if gameState.isWin() or gameState.isLose() or pacmanDepth == self.depth:
            return self.evaluationFunction(gameState)

        legalActions = gameState.getLegalActions(agentIndex)
        if not legalActions:
            return self.evaluationFunction(gameState)

        nextAgent = (agentIndex + 1) % numAgents
        nextDepth = pacmanDepth + 1 if nextAgent == 0 else pacmanDepth

        if agentIndex == 0:
            value = float("-inf")
            for action in legalActions:
                successor = gameState.generateSuccessor(agentIndex, action)
                value = max(value, self._expectimax(successor, nextAgent, nextDepth, numAgents))
            return value

        # Ghost层：均匀随机 -> 取所有后继的平均值
        probability = 1.0 / len(legalActions)
        expected_value = 0.0
        for action in legalActions:
            successor = gameState.generateSuccessor(agentIndex, action)
            expected_value += probability * self._expectimax(
                successor, nextAgent, nextDepth, numAgents
            )
        return expected_value

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>
    """
    # ????????????????????????
    if currentGameState.isWin():
        return float("inf")
    if currentGameState.isLose():
        return float("-inf")

    score = currentGameState.getScore()
    pacmanPos = currentGameState.getPacmanPosition()
    foodList = currentGameState.getFood().asList()
    capsules = currentGameState.getCapsules()
    ghostStates = currentGameState.getGhostStates()

    # ?????????????????? Pacman ????
    if foodList:
        nearestFood = min(manhattanDistance(pacmanPos, food) for food in foodList)
        score += 15.0 / (nearestFood + 1)

    # ????????????????????????
    score -= 6.0 * len(foodList)
    score -= 20.0 * len(capsules)

    # ?????????????????????
    if capsules:
        nearestCapsule = min(manhattanDistance(pacmanPos, cap) for cap in capsules)
        score += 12.0 / (nearestCapsule + 1)

    # ??????????????????????????
    for ghostState in ghostStates:
        ghostPos = ghostState.getPosition()
        distance = manhattanDistance(pacmanPos, ghostPos)
        scaredTimer = ghostState.scaredTimer

        if scaredTimer > 0:
            score += 25.0 / (distance + 1)
            if distance == 0:
                score += 200
        else:
            if distance <= 1:
                score -= 250
            else:
                score -= 10.0 / distance

    return score

# Abbreviation
better = betterEvaluationFunction
