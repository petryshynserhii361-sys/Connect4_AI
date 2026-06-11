#include <iostream>
#include <vector>
#include <algorithm>
#include <array>
#include <chrono>
#include <random>
using namespace std;

class AIPlayer {
public:
    float myScore = 0;
    int DEPTH_LIMIT;
    vector<float> parameters;
    int me;
    AIPlayer(vector<float> params, int me, int depth_limit) : parameters(params), me(me), DEPTH_LIMIT(depth_limit) {}
    float evaluateBoard(const int board[], int player, int viewer);
    bool is4(const int board[], int player);
    void getBothX(const int board[], int viewer, std::array<int, 5>& myCounts, std::array<int, 5>& opCounts);
    vector<float> getBestMove(int* board, int* columnHeights, double timeLimitMs);
    float recursiveMinimax(int* board, int player, int depth, float alpha, float beta, int* columnHeights, std::chrono::time_point<std::chrono::high_resolution_clock>& startTime, double timeLimitMs, bool& timeOut);
    bool isTimeUp(std::chrono::time_point<std::chrono::high_resolution_clock> startTime, double limitMs);
private:
    static const int ROWS = 6;
    static const int COLS = 7;
};

bool AIPlayer::isTimeUp(std::chrono::time_point<std::chrono::high_resolution_clock> startTime, double limitMs) {
    auto now = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed = now - startTime;
    return elapsed.count() >= limitMs;
}

void AIPlayer::getBothX(const int board[], int viewer, std::array<int, 5>& myCounts, std::array<int, 5>& opCounts) {
    myCounts.fill(0);
    opCounts.fill(0);
    int opponent = 1 - viewer;

    // 1. Horizontal Windows
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j <= COLS - 4; j++) {
            int idx = i * COLS + j;
            int viewerPieces = (board[idx] == viewer) + (board[idx+1] == viewer) + (board[idx+2] == viewer) + (board[idx+3] == viewer);
            int opponentPieces = (board[idx] == opponent) + (board[idx+1] == opponent) + (board[idx+2] == opponent) + (board[idx+3] == opponent);
            
            if (opponentPieces == 0 && viewerPieces > 0) myCounts[viewerPieces]++;
            if (viewerPieces == 0 && opponentPieces > 0) opCounts[opponentPieces]++;
        }
    }

    // 2. Vertical Windows
    for (int j = 0; j < COLS; j++) {
        for (int i = 0; i <= ROWS - 4; i++) {
            int idx = i * COLS + j;
            int viewerPieces = (board[idx] == viewer) + (board[idx + COLS] == viewer) + (board[idx + 2*COLS] == viewer) + (board[idx + 3*COLS] == viewer);
            int opponentPieces = (board[idx] == opponent) + (board[idx + COLS] == opponent) + (board[idx + 2*COLS] == opponent) + (board[idx + 3*COLS] == opponent);

            if (opponentPieces == 0 && viewerPieces > 0) myCounts[viewerPieces]++;
            if (viewerPieces == 0 && opponentPieces > 0) opCounts[opponentPieces]++;
        }
    }

    // 3. Diagonal Down-Right (\) Windows
    for (int i = 0; i <= ROWS - 4; i++) {
        for (int j = 0; j <= COLS - 4; j++) {
            int idx = i * COLS + j;
            int viewerPieces = (board[idx] == viewer) + (board[idx + COLS + 1] == viewer) + (board[idx + 2*COLS + 2] == viewer) + (board[idx + 3*COLS + 3] == viewer);
            int opponentPieces = (board[idx] == opponent) + (board[idx + COLS + 1] == opponent) + (board[idx + 2*COLS + 2] == opponent) + (board[idx + 3*COLS + 3] == opponent);

            if (opponentPieces == 0 && viewerPieces > 0) myCounts[viewerPieces]++;
            if (viewerPieces == 0 && opponentPieces > 0) opCounts[opponentPieces]++;
        }
    }

    // 4. Diagonal Up-Right (/) Windows
    for (int i = 3; i < ROWS; i++) {
        for (int j = 0; j <= COLS - 4; j++) {
            int idx = i * COLS + j;
            int viewerPieces = (board[idx] == viewer) + (board[idx - COLS + 1] == viewer) + (board[idx - 2*COLS + 2] == viewer) + (board[idx - 3*COLS + 3] == viewer);
            int opponentPieces = (board[idx] == opponent) + (board[idx - COLS + 1] == opponent) + (board[idx - 2*COLS + 2] == opponent) + (board[idx - 3*COLS + 3] == opponent);

            if (opponentPieces == 0 && viewerPieces > 0) myCounts[viewerPieces]++;
            if (viewerPieces == 0 && opponentPieces > 0) opCounts[opponentPieces]++;
        }
    }
}

float AIPlayer::evaluateBoard(const int board[], int player, int viewer) {
    // Definitive wins are already caught by recursiveMinimax terminal checks, but we maintain safety
    if (is4(board, viewer))     return parameters[0];
    if (is4(board, 1 - viewer)) return -parameters[0];

    std::array<int, 5> myCounts;
    std::array<int, 5> opCounts;
    
    // Call the single pass analyzer instead of two sequential getX loops
    getBothX(board, viewer, myCounts, opCounts);
    
    // Move advantage multipliers based on whose active turn it is
    float my_multiplier = (player == viewer) ? parameters[4] : 1.0f;
    float op_multiplier = (player != viewer) ? parameters[4] : 1.0f;

    float scorefrom3 = (myCounts[3] * my_multiplier) - (opCounts[3] * op_multiplier);
    float scorefrom2 = (myCounts[2] * my_multiplier) - (opCounts[2] * op_multiplier);
    float scorefrom1 = (myCounts[1] * my_multiplier) - (opCounts[1] * op_multiplier);

    // Center control points evaluation
    float scorefromcenter = 0;
    const int centerBonus[] = {0, 1, 2, 3, 2, 1, 0}; // Precalculated (COLS/2 - abs(j - COLS/2))
    
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            int cellValue = board[i * COLS + j];
            if (cellValue == viewer) {
                scorefromcenter += centerBonus[j] * parameters[5];
            } else if (cellValue == 1 - viewer) {
                scorefromcenter -= centerBonus[j] * parameters[5];
            }
        }
    }

    return (scorefrom3 * parameters[1]) + (scorefrom2 * parameters[2]) + (scorefrom1 * parameters[3]) + scorefromcenter;
}

bool AIPlayer::is4(const int board[], int player) {
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS - 3; j++) {
            if (board[i*COLS+j] != player) continue; // Quick check to skip unnecessary comparisons
            if (board[i * COLS + j] == player && player == board[i * COLS + j+1] && player == board[i * COLS + j+2] && player == board[i * COLS + j+3]) {
                return true;
            }
        }
    }
    // Check vertical
    for (int i = 0; i < ROWS - 3; i++) {
        for (int j = 0; j < COLS; j++) {
            if (board[i*COLS+j] != player) continue;
            if (board[i * COLS + j] == player && player == board[(i+1) * COLS + j] && player == board[(i+2) * COLS + j] && player == board[(i+3) * COLS + j]) {
                return true;
            }
        }
    }
    // Check diagonal
    for (int i = 0; i < ROWS - 3; i++) {
        for (int j = 0; j < COLS - 3; j++) {
            if (board[i*COLS+j] != player) continue;
            if (board[i * COLS + j] == player && player == board[(i+1) * COLS + j+1] && player == board[(i+2) * COLS + j+2] && player == board[(i+3) * COLS + j+3]) {
                return true;
            }
        }
    }
    for (int i = 3; i < ROWS; i++) {
        for (int j = 0; j < COLS - 3; j++) {
            if (board[i*COLS+j] != player) continue;
            if (board[i * COLS + j] == player && player == board[(i-1) * COLS + j+1] && player == board[(i-2) * COLS + j+2] && player == board[(i-3) * COLS + j+3]) {
                return true;
            }
        }
    }
    return false;
}

vector<float> AIPlayer::getBestMove(int* board, int* columnHeights, double timeLimitMs) {
    vector<float> absoluteBestMove = {-1, 0.0f}; // Default fallback (center column)
    
    auto startTime = std::chrono::high_resolution_clock::now();
    int currentDepth = 1;
    bool timeOut = false;

    // Keep searching deeper until time runs out or we hit a max limit (e.g., 42 spots total)
    while (currentDepth <= 42) {
        vector<float> bestMoveAtThisDepth = {0, -1e9f};
        bool firstMoveSet = false;

        for (const int& move : {3, 4, 2, 5, 1, 6, 0}) {
            // Early exit check between top-level branches
            if (isTimeUp(startTime, timeLimitMs)) {
                timeOut = true;
                break;
            }

            int targetRow = columnHeights[move];
            if (targetRow >= 0 && board[targetRow * COLS + move] == -1) {
                board[targetRow * COLS + move] = me;
                columnHeights[move]--;

                // Pass the timer details and a timeOut reference down into minimax
                float score = recursiveMinimax(board, 1 - me, currentDepth - 1, -1e9f, 1e9f, columnHeights, startTime, timeLimitMs, timeOut);

                columnHeights[move]++;
                board[targetRow * COLS + move] = -1;

                if (timeOut) break; // Discard this depth's calculation if we ran out of time mid-search

                if (!firstMoveSet || score > bestMoveAtThisDepth[1]) {
                    bestMoveAtThisDepth[0] = (float)move;
                    bestMoveAtThisDepth[1] = score;
                    firstMoveSet = true;
                }
            }
        }

        if (timeOut) {
            break; // Stop going deeper; time limit reached!
        }

        // Successfully completed this entire depth level! Save it as our best answer so far.
        absoluteBestMove = bestMoveAtThisDepth;

        // OPTIMIZATION: If the AI finds a guaranteed unblockable win at this depth, stop searching completely!
        if (absoluteBestMove[1] >= parameters[0]) {
            break;
        }

        currentDepth++;
    }

    return absoluteBestMove;
}

float AIPlayer::recursiveMinimax(int* board, int player, int depth, float alpha, float beta, int* columnHeights, std::chrono::time_point<std::chrono::high_resolution_clock>& startTime, double timeLimitMs, bool& timeOut) {
    // 1. Check if we already ran out of time
    if (timeOut || isTimeUp(startTime, timeLimitMs)) {
        timeOut = true;
        return 0;
    }

    if (is4(board, me))     { return parameters[0] + depth; }
    if (is4(board, 1 - me)) { return -parameters[0] - depth; }
    if (depth == 0)         { return evaluateBoard(board, player, me); }

    if (player == me) {
        float maxEval = -1e9f;
        for (const int& move : {3, 4, 2, 5, 1, 6, 0}) {
            int targetRow = columnHeights[move];
            if (targetRow >= 0 && board[targetRow * COLS + move] == -1) {
                board[targetRow * COLS + move] = player;
                columnHeights[move]--;

                float value = recursiveMinimax(board, 1 - player, depth - 1, alpha, beta, columnHeights, startTime, timeLimitMs, timeOut);

                columnHeights[move]++;
                board[targetRow * COLS + move] = -1;

                if (timeOut) return 0; // Quick unwind stack if timed out

                maxEval = max(maxEval, value);
                alpha = max(alpha, value);
                if (beta <= alpha) break;
            }
        }
        return (maxEval != -1e9f) ? maxEval : 0;
    } else {
        float minEval = 1e9f;
        for (const int& move : {3, 4, 2, 5, 1, 6, 0}) {
            int targetRow = columnHeights[move];
            if (targetRow >= 0 && board[targetRow * COLS + move] == -1) {
                board[targetRow * COLS + move] = player;
                columnHeights[move]--;

                float value = recursiveMinimax(board, 1 - player, depth - 1, alpha, beta, columnHeights, startTime, timeLimitMs, timeOut);

                columnHeights[move]++;
                board[targetRow * COLS + move] = -1;

                if (timeOut) return 0; // Quick unwind stack if timed out

                minEval = min(minEval, value);
                beta = min(beta, value);
                if (beta <= alpha) break;
            }
        }
        return (minEval != 1e9f) ? minEval : 0;
    }
}

class Connect4 {
public:
    int board[42];
    Connect4() {
        for (int i = 0; i < 42; i++) {
            board[i] = -1;
        }
    }
    int currentPlayer = 0;
    void printBoard();
    bool makeMove(int col, int* columnHeights);
    int getWinner();
private:
    static const int ROWS = 6;
    static const int COLS = 7;
};

void Connect4::printBoard() {
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            if (board[i * COLS + j] == -1) {
                std::cout << "| ";
            } else {
                std::cout << "|" << board[i * COLS + j];
            }
        }
        std::cout << "|" << std::endl;
    }
}

bool Connect4::makeMove(int col, int* columnHeights) {
    if (columnHeights[col]>=0) {
        board[columnHeights[col] * COLS + col] = currentPlayer;
        columnHeights[col]--;
        currentPlayer = 1 - currentPlayer;
        return true;
    }
    return false;
}

int Connect4::getWinner() {
    // Check horizontal
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS - 3; j++) {
            if (board[i * COLS + j] != -1 && board[i * COLS + j] == board[i * COLS + j+1] && board[i * COLS + j] == board[i * COLS + j+2] && board[i * COLS + j] == board[i * COLS + j+3]) {
                return board[i * COLS + j];
            }
        }
    }
    // Check vertical
    for (int i = 0; i < ROWS - 3; i++) {
        for (int j = 0; j < COLS; j++) {
            if (board[i * COLS + j] != -1 && board[i * COLS + j] == board[(i+1) * COLS + j] && board[i * COLS + j] == board[(i+2) * COLS + j] && board[i * COLS + j] == board[(i+3) * COLS + j]) {
                return board[i * COLS + j];
            }
        }
    }
    // Check diagonal
    for (int i = 0; i < ROWS - 3; i++) {
        for (int j = 0; j < COLS - 3; j++) {
            if (board[i * COLS + j] != -1 && board[i * COLS + j] == board[(i+1) * COLS + j+1] && board[i * COLS + j] == board[(i+2) * COLS + j+2] && board[i * COLS + j] == board[(i+3) * COLS + j+3]) {
                return board[i * COLS + j];
            }
        }
    }
    // Check anti-diagonal
    for (int i = 3; i < ROWS; i++) {
        for (int j = 0; j < COLS - 3; j++) {
            if (board[i * COLS + j] != -1 && board[i * COLS + j] == board[(i-1) * COLS + j+1] && board[i * COLS + j] == board[(i-2) * COLS + j+2] && board[i * COLS + j] == board[(i-3) * COLS + j+3]) {
                return board[i * COLS + j];
            }
        }
    }
    return -1; // No winner
}

int main() {
    AIPlayer myai({100000, 15, 2.5, 1, 1.2, 1.3}, 1, 42);
    //AIPlayer genai({100000, 42, 26.7, 15, 1.3, 1.4}, 0, 42);

    Connect4 game;

    int columnHeights[7] = {5, 5, 5, 5, 5, 5, 5};
    while (game.getWinner() == -1 && any_of(game.board, game.board + 42, [](int v){return v == -1;})) {
        if (game.currentPlayer == myai.me) {
            auto bestMove = myai.getBestMove(game.board, columnHeights, 1000); //time limit
            int col = bestMove[0];
            if (col == -1) {
                break;
            }
            game.makeMove(col, columnHeights);
        } else {
            game.printBoard();
            cout<<"Make a move: ";
            int col;
            cin>>col;
            game.makeMove(col, columnHeights);
        }
    }
    game.printBoard();
    cout<<"The winner is: "<<game.getWinner()<<endl;
    return 0;
}