import chess
import numpy as np


def print_board(board):
    output = []
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            offset = 0 if piece.color == chess.WHITE else 10
            output.append(offset + piece.piece_type - 1)
        else:
            output.append(-1)
    return list(reversed(output))


def board_to_onehot(board: chess.Board):
    piece_to_index = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5
    }

    onehot = np.zeros((8, 8, 13), dtype=np.float32)

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            row = 7 - (square // 8)
            col = square % 8
            index = piece_to_index[piece.piece_type] + (0 if piece.color == chess.WHITE else 6)
            onehot[row, col, index] = 1.0

    # Side to move channel (channel 12)
    side_to_move = 1.0 if board.turn == chess.WHITE else 0.0
    onehot[:, :, 12] = side_to_move

    return onehot


board = chess.Board()
encoded = board_to_onehot(board)
#print(encoded[1, :, :]) 
#print(board.is_checkmate())
#print(board.turn)
#print(chess.Move.from_uci("e2e4"))
print(board)
print(print_board(board))
