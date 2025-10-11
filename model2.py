from operator import is_
from tracemalloc import start
from game import Game
import pygame
import numpy as np
import random
import chess
import chess.engine
import time
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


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
        chess.KING: 100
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

def evaluate_board(board):
    if board.is_checkmate():
        return (float('-inf'), float('inf')) if board.turn else (float('inf'), float('-inf'))

    piece_values = {
        chess.PAWN: 1,
        chess.KNIGHT: 3,
        chess.BISHOP: 3.25,
        chess.ROOK: 5,
        chess.QUEEN: 9,
    }

    white_score = 0
    black_score = 0

    for piece_type, value in piece_values.items():
        white_score += len(board.pieces(piece_type, chess.WHITE)) * value
        black_score += len(board.pieces(piece_type, chess.BLACK)) * value

    def king_safety_score(color):
        king_square = board.king(color)
        score = 0
        if king_square is None:
            return -100
        
        if board.fullmove_number > 30:
            return 0
        
        if color == chess.WHITE:
            if king_square == chess.G1 or king_square == chess.C1:
                score += 1  # Castled position
            elif king_square == chess.E1:
                score += .5  # Not yet castled, but safe
        elif color == chess.BLACK:
            if king_square == chess.G8 or king_square == chess.C8:
                score += 1
            elif king_square == chess.E8:
                score += .5

        surrounding = list(chess.SquareSet(chess.BB_KING_ATTACKS[king_square]))
        pawns_near = sum(1 for sq in surrounding if board.piece_at(sq) == chess.Piece(chess.PAWN, color))
        score += pawns_near * 0.05

        opp_color = not color
        opp_king_square = board.king(opp_color)
        
        if opp_king_square is not None:
            return 100
        
        king_moves = chess.SquareSet(chess.BB_KING_ATTACKS[opp_king_square])
        king_moves = [sq for sq in king_moves if not (board.color_at(sq) == opp_color)]

        unsafe_squares = sum(1 for sq in king_moves if board.is_attacked_by(color, sq))

        score += unsafe_squares
        return score

    white_score += king_safety_score(chess.WHITE)
    black_score += king_safety_score(chess.BLACK)

    white_mobility = len(list(board.legal_moves)) if board.turn == chess.WHITE else 0
    board.turn = not board.turn
    black_mobility = len(list(board.legal_moves)) if board.turn == chess.BLACK else 0
    board.turn = not board.turn

    white_score += white_mobility * 0.01
    black_score += black_mobility * 0.01

    def pawn_structure_penalty(color):
        pawns = board.pieces(chess.PAWN, color)
        files = [chess.square_file(sq) for sq in pawns]
        penalty = 0
        for f in set(files):
            if files.count(f) > 1:
                penalty += 0.1 * (files.count(f) - 1)
            if f not in [file - 1 for file in files] and f not in [file + 1 for file in files]:
                penalty += 0.1
        return penalty

    white_score -= pawn_structure_penalty(chess.WHITE)
    black_score -= pawn_structure_penalty(chess.BLACK)

    return white_score, black_score


def int_to_char(i):
    """Convert an integer to a chess file character."""
    return chr(ord('a') + i)

def generate_move(model, game):
    legal_moves = list(game.legal_moves)

    # Predict probabilities over all possible 4096 moves
    logits = model.predict(board_to_onehot(game).reshape(1, 8, 8, 13), verbose=0)[0]

    # Mask illegal moves
    mask = np.zeros_like(logits)
    for move in legal_moves:
        idx = move_to_index(move)  # Convert move to int 0–4095
        mask[idx] = 1

    masked_logits = logits * mask
    if np.sum(masked_logits) == 0:
        # fallback if logits are all zero or invalid
        return random.choice(legal_moves)

    probs = masked_logits / np.sum(masked_logits)  # Re-normalize
    best_index = np.argmax(probs)
    best_move = index_to_move(best_index)  # Convert back to chess.Move

    return best_move

def move_to_index(move):
    return move.from_square * 64 + move.to_square

def index_to_move(index):
    from_square = index // 64
    to_square = index % 64
    return chess.Move(from_square, to_square)

def minimax(node, depth, is_maximizing, alpha, beta):
    if depth == 0 or node.is_game_over():
        eval_white, eval_black = evaluate_board(node)
        eval = float(eval_white - eval_black)
        return eval, None

    best_move = None

    if is_maximizing:
        max_eval = float('-inf')
        for move in node.legal_moves:
            node.push(move)
            eval, _ = minimax(node, depth - 1, False, alpha, beta)
            if node.is_castling(move):
                eval += 3
            node.pop()
            if eval > max_eval:
                max_eval = eval
                best_move = move
            alpha = max(alpha, eval)
            if beta <= alpha:
                break
        return max_eval, best_move
    else:
        min_eval = float('inf')
        for move in node.legal_moves:
            node.push(move)
            eval, _ = minimax(node, depth - 1, True, alpha, beta)
            if node.is_castling(move):
                eval -= 3
            node.pop()
            if eval < min_eval:
                min_eval = eval
                best_move = move
            beta = min(beta, eval)
            if eval <= alpha:
                break
        return min_eval, best_move

    

def play_move(game, depth):
    if game.is_checkmate() or game.is_stalemate() or game.is_insufficient_material() or game.is_seventyfive_moves() or game.is_fivefold_repetition():
        return 0 

    is_white = game.turn
    #prev_score = evaluate_board(game)[0 if is_white else 1]
    
    score, move = minimax(game, depth, is_white, alpha=float('-inf'), beta=float('inf'))

    #move = generate_move(model, game)
    if move not in game.legal_moves:
        return 0

    game.push(move)
    return score, move
    # new_score = 0.0
    # new_score = evaluate_board(game)[0 if is_white else 1]

    # if new_score > prev_score:
    #     return 1
    # elif new_score < prev_score:
    #     return 0
    # else:
    #     return 0.5

def minimax_game(depth):
    #start = time.time()
    game = chess.Board()

    for i in range(100):
        #score, move = 
        play_move(game, depth)
        # print(f"Move {i + 1} from {'White' if not game.turn else 'Black'}: {move} (Score: {score})")
        # print(game)
        # print("")
        if game.is_game_over():
            print("Game Over!")
            print("Result:", "White wins" if game.is_checkmate() and not game.turn else "Black wins" if game.is_checkmate() else "Draw")
            break
        
    #end = time.time()
    #print("python-chess time:", end - start)
    #print("Game Over!")
    #print("Result:", "White wins" if game.is_checkmate() and game.turn else "Black wins" if game.is_checkmate() else "Draw")

def against_minimax(depth):
    running = True
    game = chess.Board()
    game_visuals = Game()  # Create a single instance of Game
    pieces = game_visuals.new_game()  # Start a new game and place pieces on the board
    is_white = True

    #selected_piece = None
    #offset_x, offset_y = 0, 0
    input_text = ""
    
    font = pygame.font.SysFont(None, 36)

    # Main game loop
    while running:
        game_visuals.draw_board()  # Draw the chessboard

        # Draw all pieces on the board
        for piece in pieces:
            piece.draw(game_visuals.window)

        # Display the text input
        input_surface = font.render(input_text, True, (255, 255, 255))
        game_visuals.window.blit(input_surface, (10, game_visuals.HEIGHT - 40))  # Display input at the bottom of the screen

        if not is_white:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break

                # Handle key press events
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RETURN:  # When Enter is pressed
                        # Parse the input string and move the piece
                        try:
                            move = input_text.strip()
                            uci_move = ""
                            for i in range(0, 4):
                                uci_move += move[i]
                            game_move = chess.Move.from_uci(uci_move)
                            if game_move in game.legal_moves:
                                # Move the piece
                                if game.is_castling(game_move):
                                    if move == "e1g1" :
                                        game_visuals.move_piece("h1f1")
                                    elif move == "e1c1":
                                        game_visuals.move_piece("a1d1")
                                    elif move == "e8g8":
                                        game_visuals.move_piece("h8f8")
                                    elif move == "e8c8":
                                        game_visuals.move_piece("a8d8")
                                game_visuals.move_piece(move)
                                game.push(game_move)  # Update the chess.Board with the move

                                is_white = not is_white
                            else:
                                print(f"Invalid move: {move}.")
                                input_text = ""
                            
                        except Exception as e:
                            print(f"Error: {e}")

                        input_text = ""  # Clear the input after processing

                    elif event.key == pygame.K_BACKSPACE:  # Handle backspace
                        input_text = input_text[:-1]

                    else:
                        # Append the typed character to the input text
                        input_text += event.unicode
            
        else:
            # AI's turn
            score, move = play_move(game, depth)
            game_visuals.move_piece(move)
            is_white = not is_white

                
        pygame.display.flip()  # Update the display
        #print("state", game.get_state())
        #print("legal moves", game.get_legal_moves())

    print(game)
    # for move in game.legal_moves:
    #     print(f"Legal move: {move}")
    pygame.quit()  # Quit pygame when done


def start_game():
    running = True
    game = chess.Board()
    game_visuals = Game()  # Create a single instance of Game
    pieces = game_visuals.new_game()  # Start a new game and place pieces on the board

    #selected_piece = None
    #offset_x, offset_y = 0, 0
    input_text = ""
    
    font = pygame.font.SysFont(None, 36)

    # Main game loop
    while running:
        game_visuals.draw_board()  # Draw the chessboard

        # Draw all pieces on the board
        for piece in pieces:
            piece.draw(game_visuals.window)

        # Display the text input
        input_surface = font.render(input_text, True, (255, 255, 255))
        game_visuals.window.blit(input_surface, (10, game_visuals.HEIGHT - 40))  # Display input at the bottom of the screen

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break

            # Handle key press events
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:  # When Enter is pressed
                    # Parse the input string and move the piece
                    try:
                        move = input_text.strip()
                        # Move the piece
                        game_visuals.move_piece(move)
                        game.push(chess.Move.from_uci(move))  # Update the chess.Board with the move
                        
                    except Exception as e:
                        print(f"Error: {e}")
                    input_text = ""  # Clear the input after processing

                elif event.key == pygame.K_BACKSPACE:  # Handle backspace
                    input_text = input_text[:-1]

                else:
                    # Append the typed character to the input text
                    input_text += event.unicode

                
        pygame.display.flip()  # Update the display
        #print("state", game.get_state())
        #print("legal moves", game.get_legal_moves())

    print(game)
    for move in game.legal_moves:
        print(f"Legal move: {move}")
    pygame.quit()  # Quit pygame when done


def stockfish():
    engine = chess.engine.SimpleEngine.popen_uci(r".\stockfish\stockfish-windows-x86-64-avx2.exe")

    board = chess.Board()
    while not board.is_game_over():
        result = engine.play(board, chess.engine.Limit(depth=30))
        board.push(result.move)
        print(board)
        print("")
    print("Result:", board.result())
    engine.quit()

if __name__ == "__main__":
    #start_game()
    #player_vs_ai(player_color='white')
    #minimax_game(4)
    against_minimax(4)

    # start = time.time()
    # minimax_game(1)
    # end = time.time()
    # print("Total time depth 1:", end - start)

    # start = time.time()
    # minimax_game(2)
    # end = time.time()
    # print("Total time depth 2:", end - start)

    # start = time.time()
    # minimax_game(3)
    # end = time.time()
    # print("Total time depth 3:", end - start)

    # start = time.time()
    # minimax_game(4)
    # end = time.time()
    # print("Total time depth 4:", end - start)

    # game = chess.Board()
    # is_white = False
    # start = time.time()

    # game.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    # minimax(game, 1, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    # minimax(game, 1, is_white, float('-inf'), float('inf'))
    # game.set_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    # minimax(game, 1, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkbnr/ppp1pppp/8/3p4/2P5/8/PP1PPPPP/RNBQKBNR b KQkq c3 0 2")
    # minimax(game, 1, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkb1r/ppp2ppp/4pn2/3p4/2P5/5N2/PP1PPPPP/RNBQKB1R w KQkq - 2 4")
    # minimax(game, 1, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 4 6")
    # minimax(game, 1, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbq1rk1/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 5 5")
    # minimax(game, 1, is_white, float('-inf'), float('inf'))
    # game.set_fen("r1bqk2r/pppp1ppp/2n2n2/1B2p3/3PP3/5N2/PPP2PPP/RNBQ1RK1 b kq - 4 5")
    # minimax(game, 1, is_white, float('-inf'), float('inf'))
    # game.set_fen("8/8/8/8/4k3/8/4P3/4K3 w - - 0 1")
    # minimax(game, 1, is_white, float('-inf'), float('inf'))

    # end = time.time()
    # avg1 = (end - start) / 10
    # print("Evaluation time for depth 1:", end - start)
    # print("Average time per move:", avg1)

    # start = time.time()
    
    # game.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    # minimax(game, 2, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    # minimax(game, 2, is_white, float('-inf'), float('inf'))
    # game.set_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    # minimax(game, 2, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkbnr/ppp1pppp/8/3p4/2P5/8/PP1PPPPP/RNBQKBNR b KQkq c3 0 2")
    # minimax(game, 2, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkb1r/ppp2ppp/4pn2/3p4/2P5/5N2/PP1PPPPP/RNBQKB1R w KQkq - 2 4")
    # minimax(game, 2, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 4 6")
    # minimax(game, 2, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbq1rk1/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 5 5")
    # minimax(game, 2, is_white, float('-inf'), float('inf'))
    # game.set_fen("r1bqk2r/pppp1ppp/2n2n2/1B2p3/3PP3/5N2/PPP2PPP/RNBQ1RK1 b kq - 4 5")
    # minimax(game, 2, is_white, float('-inf'), float('inf'))
    # game.set_fen("8/8/8/8/4k3/8/4P3/4K3 w - - 0 1")
    # minimax(game, 2, is_white, float('-inf'), float('inf'))

    # end = time.time()
    # avg2 = (end - start) / 10
    # print("Evaluation time for depth 2:", end - start)
    # print("Average time per move:", avg2)

    # start = time.time()
    
    # game.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    # minimax(game, 3, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    # minimax(game, 3, is_white, float('-inf'), float('inf'))
    # game.set_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    # minimax(game, 3, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkbnr/ppp1pppp/8/3p4/2P5/8/PP1PPPPP/RNBQKBNR b KQkq c3 0 2")
    # minimax(game, 3, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkb1r/ppp2ppp/4pn2/3p4/2P5/5N2/PP1PPPPP/RNBQKB1R w KQkq - 2 4")
    # minimax(game, 3, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 4 6")
    # minimax(game, 3, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbq1rk1/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 5 5")
    # minimax(game, 3, is_white, float('-inf'), float('inf'))
    # game.set_fen("r1bqk2r/pppp1ppp/2n2n2/1B2p3/3PP3/5N2/PPP2PPP/RNBQ1RK1 b kq - 4 5")
    # minimax(game, 3, is_white, float('-inf'), float('inf'))
    # game.set_fen("8/8/8/8/4k3/8/4P3/4K3 w - - 0 1")
    # minimax(game, 3, is_white, float('-inf'), float('inf'))

    # end = time.time()
    # avg3 = (end - start) / 10
    # print("Evaluation time for depth 3:", end - start)
    # print("Average time per move:", avg3)

    
    # start = time.time()
    
    # game.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    # minimax(game, 4, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    # minimax(game, 4, is_white, float('-inf'), float('inf'))
    # game.set_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    # minimax(game, 4, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkbnr/ppp1pppp/8/3p4/2P5/8/PP1PPPPP/RNBQKBNR b KQkq c3 0 2")
    # minimax(game, 4, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkb1r/ppp2ppp/4pn2/3p4/2P5/5N2/PP1PPPPP/RNBQKB1R w KQkq - 2 4")
    # minimax(game, 4, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 4 6")
    # minimax(game, 4, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbq1rk1/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 5 5")
    # minimax(game, 4, is_white, float('-inf'), float('inf'))
    # game.set_fen("r1bqk2r/pppp1ppp/2n2n2/1B2p3/3PP3/5N2/PPP2PPP/RNBQ1RK1 b kq - 4 5")
    # minimax(game, 4, is_white, float('-inf'), float('inf'))
    # game.set_fen("8/8/8/8/4k3/8/4P3/4K3 w - - 0 1")
    # minimax(game, 4, is_white, float('-inf'), float('inf'))

    # end = time.time()
    # avg4 = (end - start) / 10
    # print("Evaluation time for depth 4:", end - start)
    # print("Average time per move:", avg4)

    # start = time.time()
    
    # game.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    # minimax(game, 5, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    # minimax(game, 5, is_white, float('-inf'), float('inf'))
    # game.set_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    # minimax(game, 5, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkbnr/ppp1pppp/8/3p4/2P5/8/PP1PPPPP/RNBQKBNR b KQkq c3 0 2")
    # minimax(game, 5, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkb1r/ppp2ppp/4pn2/3p4/2P5/5N2/PP1PPPPP/RNBQKB1R w KQkq - 2 4")
    # minimax(game, 5, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 4 6")
    # minimax(game, 5, is_white, float('-inf'), float('inf'))
    # game.set_fen("rnbq1rk1/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 5 5")
    # minimax(game, 5, is_white, float('-inf'), float('inf'))
    # game.set_fen("r1bqk2r/pppp1ppp/2n2n2/1B2p3/3PP3/5N2/PPP2PPP/RNBQ1RK1 b kq - 4 5")
    # minimax(game, 5, is_white, float('-inf'), float('inf'))
    # game.set_fen("8/8/8/8/4k3/8/4P3/4K3 w - - 0 1")
    # minimax(game, 5, is_white, float('-inf'), float('inf'))

    # end = time.time()
    # avg5 = (end - start) / 10
    # print("Evaluation time for depth 5:", end - start)
    # print("Average time per move:", avg5)

    # print("Growth in time per depth 21:", avg2 / avg1)
    # print("Growth in time per depth 32:", avg3 / avg2)
    # print("Growth in time per depth 43:", avg4 / avg3)
    # print("Growth in time per depth 54:", avg5 / avg4)

    # print("Total Growth in time:", avg5 / avg1)

