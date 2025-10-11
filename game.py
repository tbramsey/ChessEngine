import pygame
import tensorflow as tf
import numpy as np

class Piece:
    def __init__(self, x, y, color, piece_type):
        self.hasMoved = False
        self.square = (x * 10 + (7-y) + 11) 
        self.x = x * Game.SQUARE_SIZE  # Position based on square index
        self.y = y * Game.SQUARE_SIZE
        self.color = color
        self.piece_type = piece_type  # 0 = pawn, 1 = rook, etc.
        self.image = None
        self.rect = None 
        if Game.window is not None:
            self.image = self.load_image(piece_type)
            self.image = pygame.transform.scale(self.image, (Game.SQUARE_SIZE * .8, Game.SQUARE_SIZE * .8))  # Scale to 80% of square size

            # Center the image in the square
            self.rect = pygame.Rect(
                self.x + (Game.SQUARE_SIZE - self.image.get_width()) // 2,  # Horizontally center
                self.y + (Game.SQUARE_SIZE - self.image.get_height()) // 2,  # Vertically center
                self.image.get_width(),
                self.image.get_height()
            )

    def load_image(self, piece_type):
        """Load and color the image based on piece type and color."""
        if piece_type == 0:
            img = pygame.image.load("images/pawn.png")
        elif piece_type == 1:
            img = pygame.image.load("images/rook.png")
        elif piece_type == 2:
            img = pygame.image.load("images/knight.png")
        elif piece_type == 3:
            img = pygame.image.load("images/bishop.png")
        elif piece_type == 4:
            img = pygame.image.load("images/queen.png")
        elif piece_type == 5:
            img = pygame.image.load("images/king.png")
        else:
            raise ValueError(f"Invalid piece type: {piece_type}")

        # If the piece is white, tint the image
        if self.color == Game.WHITE:
            img = self.tint_image(img)

        return img


    def tint_image(self, img):
        """Apply a white tint to the image."""
        img = img.convert_alpha()
        width, height = img.get_width(), img.get_height()
        
        for x in range(width):
            for y in range(height):
                color = img.get_at((x, y))
                if color[3] > 0:  # Ignore fully transparent pixels
                    img.set_at((x, y), (180, 180, 180, color[3]))  # Set RGB to light gray, keep alpha
        return img

    def draw(self, window):
        """Draw the piece on the board."""
        window.blit(self.image, (self.rect.x, self.rect.y))

    def update_position(self, x, y, color, piece_type):
        """Update the piece's position."""
        self.hasMoved = True
        self.x = x
        self.y = y
        self.color = color
        self.piece_type = piece_type
        if Game.window is not None:
            self.rect.x = x + (Game.SQUARE_SIZE - self.image.get_width()) // 2
            self.rect.y = y + (Game.SQUARE_SIZE - self.image.get_height()) // 2
            self.image = self.load_image(piece_type)
            self.image = pygame.transform.scale(self.image, (Game.SQUARE_SIZE * .8, Game.SQUARE_SIZE * .8))

    def copy(self):
        new_piece = Piece(self.x // Game.SQUARE_SIZE, self.y // Game.SQUARE_SIZE, self.color, self.piece_type)
        new_piece.hasMoved = self.hasMoved
        new_piece.square = self.square
        return new_piece


class Game:
    # Constants
    WIDTH, HEIGHT = 600, 600
    ROWS, COLS = 8, 8
    SQUARE_SIZE = WIDTH // COLS
    WHITE = (238, 238, 210)
    BLACK = (118, 150, 86)
    current_color = WHITE
    score = 0
    pieces = []
    my_pieces = []
    opp_pieces = []
    state = None
    prestate = None
    window = None

    def __init__(self, headless=False):
        if not headless:
            pygame.init()
            Game.window = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
            pygame.display.set_caption("Chess Game")


    def draw_board(self):
        """Draws the chessboard."""
        for row in range(self.ROWS):
            for col in range(self.COLS):
                color = Game.WHITE if (row + col) % 2 == 0 else Game.BLACK
                pygame.draw.rect(self.window, color, (col * self.SQUARE_SIZE, row * self.SQUARE_SIZE, self.SQUARE_SIZE, self.SQUARE_SIZE))

    def new_game(self):
        """Starts a new game by drawing the board and placing pieces."""
        if self.window is not None:
            self.draw_board()
        # Place black pawns (row 1) and white pawns (row 6)
        for col in range(self.COLS):
            piece = Piece(col, 1, self.BLACK, 0)  # Black pawns are on row 1 (index 1)
            self.pieces.append(piece)
            if self.window is not None:
                piece.draw(self.window)
        for col in range(self.COLS):
            piece = Piece(col, 6, self.WHITE, 0)  # White pawns are on row 6 (index 6)
            self.pieces.append(piece)
            if self.window is not None:
                piece.draw(self.window)

        # Place black pieces (rooks, knights, bishops, etc.)
        black_pieces = [
           (0, 0, 1), (1, 0, 2), (2, 0, 3), (3, 0, 4), (4, 0, 5), (5, 0, 3), (6, 0, 2), (7, 0, 1)
        ]
        for x, y, p in black_pieces:
            piece = Piece(x, y, Game.BLACK, p)  # p = piece type (1 = rook, 2 = knight, etc.)
            self.pieces.append(piece)
            if self.window is not None:
                piece.draw(self.window)

        # Place white pieces (rooks, knights, bishops, etc.)
        white_pieces = [
            (0, 7, 1), (1, 7, 2), (2, 7, 3), (3, 7, 4), (4, 7, 5), (5, 7, 3), (6, 7, 2), (7, 7, 1)
        ]
        for x, y, p in white_pieces:
            piece = Piece(x, y, Game.WHITE, p)  # p = piece type (1 = rook, 2 = knight, etc.)
            self.pieces.append(piece)
            if self.window is not None:
                piece.draw(self.window)
        
        self.my_pieces = [piece.square for piece in self.pieces if piece.color == self.current_color]
        self.opp_pieces = [piece.square for piece in self.pieces if piece.color != self.current_color]
        if self.window is not None:
            pygame.display.flip()
        return self.pieces

    def get_state(self):
        state = []
        for row in range(self.ROWS):
            for col in range(self.COLS):
                state.append(self.get_piece_type(col, row, self.pieces))
        return state
    
    def set_state(self, state):
        self.pieces = []

        for i in range(64):
            value = state[i]
            if value == -1:
                continue

            x = i % 8
            y = i // 8

            if value >= 10:
                color = self.BLACK
                piece_type = value - 10
            else:
                color = self.WHITE
                piece_type = value

            piece = Piece(x, y, color, piece_type)
            self.pieces.append(piece)

    def get_score(self, color):
        score = .5
        for piece in self.pieces:
            if piece.color == color:
                if piece.piece_type == 0:
                    score += .01
                elif piece.piece_type == 1:
                    score += .05
                elif piece.piece_type == 2:
                    score += .03
                elif piece.piece_type == 3:
                    score += .03
                elif piece.piece_type == 4:
                    score += .09
            else:
                if piece.piece_type == 0:
                    score -= .01
                elif piece.piece_type == 1:
                    score -= .05
                elif piece.piece_type == 2:
                    score -= .03
                elif piece.piece_type == 3:
                    score -= .03
                elif piece.piece_type == 4:
                    score -= .09

        return score


    def get_piece_objects(self):
        """Return a 64-length list of Piece objects (or None) representing the board."""
        piece_objects = []
        for row in range(self.ROWS):
            for col in range(self.COLS):
                piece_objects.append(self.get_piece_object(col, row))
        return piece_objects

    def get_piece_object(self, col, row):
        """Return the Piece object at a given board position, or None if empty."""
        for piece in self.pieces:
            if piece.x // self.SQUARE_SIZE == col and piece.y // self.SQUARE_SIZE == row:
                return piece
        return None

    def get_piece_type(self, col, row, pieces):
        """Return the piece type at the given position."""
        for piece in pieces:
            if piece.x // self.SQUARE_SIZE == col and piece.y // self.SQUARE_SIZE == row:
                if piece.color == self.BLACK:
                    return piece.piece_type + 10
                elif piece.color == self.WHITE:
                    return piece.piece_type
                else:
                    return -1
        return -1

    def move_piece(self, move_str):
        move_str = str(move_str).strip()

        if len(move_str) < 4:
            print(f"Error: move_str is too short: {move_str}")
            return

        # Handle AI move format: e.g., "1222" = from 12 → 22
        if move_str.isdigit():
            try:
                from_square = int(move_str[:2])
                to_square = int(move_str[2:])

                from_file = from_square // 10
                from_rank = from_square % 10
                to_file = to_square // 10
                to_rank = to_square % 10

                from_x = from_file - 1  # file a=1 → x=0
                from_y = 8 - from_rank  # rank 1 → y=7, rank 8 → y=0
                to_x = to_file - 1
                to_y = 8 - to_rank
            except ValueError:
                print(f"Error: Invalid numeric move format: {move_str}")
            return
        else:
            # Handle standard notation like "e2e4"
            column_mapping = {'a': 0, 'b': 1, 'c': 2, 'd': 3,
                            'e': 4, 'f': 5, 'g': 6, 'h': 7}
            if move_str[0] not in column_mapping or move_str[2] not in column_mapping:
                print(f"Error: Invalid chess notation move: {move_str}")
                return
            try:
                from_x = column_mapping[move_str[0]]
                from_y = 8 - int(move_str[1])
                to_x = column_mapping[move_str[2]]
                to_y = 8 - int(move_str[3])
            except ValueError:
                print(f"Error: Invalid move format: {move_str}")
                return

        # Handle captures
        for piece in self.pieces:
            if (piece.x // self.SQUARE_SIZE == to_x and piece.y // self.SQUARE_SIZE == to_y):
                #print(f"Removing {piece.piece_type} at {to_x}, {to_y}")
                self.pieces.remove(piece)
                break

        promoted = None
        # Move the piece
        for piece in self.pieces:
            if (piece.x // self.SQUARE_SIZE == from_x and piece.y // self.SQUARE_SIZE == from_y):
                piece.update_position(to_x * self.SQUARE_SIZE, to_y * self.SQUARE_SIZE, piece.color, piece.piece_type)
                piece.square = (to_x + 1) * 10 + (8 - to_y)  # Update square in 11–88 format
                piece.hasMoved = True
                if piece.piece_type == 0:
                    row = to_y
                    if (row == 0) or (row == 7):
                        x = to_x
                        y = to_y
                        color = piece.color
                        promoted = Piece(x, y, color, 4)  # Promote to Queen
                    
                break
        
        if promoted is not None:
            self.pieces.remove(piece)
            self.pieces.append(promoted)
            #print(f"Promoted {piece.piece_type} to Queen at {to_x}, {to_y}")
        

    
    def in_check(self):
        king_square = None

        # Find the current player's king
        for piece in self.pieces:
            if piece.color == self.current_color and piece.piece_type == 5:
                king_square = piece.square
                break

        if king_square is None:
            return False  # No king found

        # Temporarily switch current_color to generate opponent moves
        original_color = self.current_color
        self.current_color = self.WHITE if original_color == self.BLACK else self.BLACK

        self.my_pieces = [piece.square for piece in self.pieces if piece.color == self.current_color]
        self.opp_pieces = [piece.square for piece in self.pieces if piece.color != self.current_color]

        for piece in self.pieces:
            if piece.color == self.current_color:
                if piece.piece_type == 0:
                    moves = self.get_pawn_moves(piece)
                elif piece.piece_type == 1:
                    moves = self.get_rook_moves(piece)
                elif piece.piece_type == 2:
                    moves = self.get_knight_moves(piece)
                elif piece.piece_type == 3:
                    moves = self.get_bishop_moves(piece)
                elif piece.piece_type == 4:
                    moves = self.get_queen_moves(piece)
                elif piece.piece_type == 5:
                    moves = self.get_king_moves(piece)
                else:
                    continue

                for move in moves:
                    to_square = move % 100
                    if to_square == king_square:
                        self.current_color = original_color
                        return True

        self.current_color = original_color  
        return False


    def get_legal_moves(self):
        valid = []

        for piece in self.pieces:
            if piece.color == self.current_color:
                if piece.piece_type == 0:
                    candidate_moves = self.get_pawn_moves(piece)
                elif piece.piece_type == 1:
                    candidate_moves = self.get_rook_moves(piece)
                elif piece.piece_type == 2:
                    candidate_moves = self.get_knight_moves(piece)
                elif piece.piece_type == 3:
                    candidate_moves = self.get_bishop_moves(piece)
                elif piece.piece_type == 4:
                    candidate_moves = self.get_queen_moves(piece)
                elif piece.piece_type == 5:
                    candidate_moves = self.get_king_moves(piece)
                else:
                    continue

                for move in candidate_moves:
                    from_square = move // 100
                    to_square = move % 100

                    current_state = self.get_state()
                    self.move_piece(str(from_square) + str(to_square))
                    

                    if not self.in_check():
                        valid.append(move)

                    self.set_state(current_state)

        return list(map(int, valid))



    def moves_to_indices(self, moves):
        indices = []
        for move in moves:
            move_str = str(move).zfill(4)
            from_square = int(move_str[:2])
            to_square = int(move_str[2:])
            from_row, from_col = divmod(from_square - 11, 10)
            to_row, to_col = divmod(to_square - 11, 10)
            move_index = (from_row * 8 + from_col) * 64 + (to_row * 8 + to_col)
            if 0 <= move_index < 4096:
                indices.append(move_index)
        return indices


    def get_pawn_moves(self, piece):
        valid = []
        my_pieces = self.my_pieces
        opp_pieces = self.opp_pieces
        sq = piece.square
        file = sq // 10  # file a=1 to h=8

        if self.current_color == self.WHITE:
            # Forward move
            if sq + 1 not in my_pieces and sq + 1 not in opp_pieces:
                valid.append(sq * 100 + sq + 1)
                if not piece.hasMoved and sq + 2 not in my_pieces and sq + 2 not in opp_pieces:
                    valid.append(sq * 100 + sq + 2)
            # Captures
            if file > 1 and (sq - 9) in opp_pieces:  # capture to the left
                valid.append(sq * 100 + sq - 9)
            if file < 8 and (sq + 11) in opp_pieces:  # capture to the right
                valid.append(sq * 100 + sq + 11)

        elif self.current_color == self.BLACK:
            # Forward move
            if sq - 1 not in my_pieces and sq - 1 not in opp_pieces:
                valid.append(sq * 100 + sq - 1)
                if not piece.hasMoved and sq - 2 not in my_pieces and sq - 2 not in opp_pieces:
                    valid.append(sq * 100 + sq - 2)
            # Captures
            if file > 1 and (sq - 11) in opp_pieces:  # capture to the left
                valid.append(sq * 100 + sq - 11)
            if file < 8 and (sq + 9) in opp_pieces:  # capture to the right
                valid.append(sq * 100 + sq + 9)

        return valid

    def get_rook_moves(self, piece):
        valid = []
        col, row = piece.square // 10, piece.square % 10
        my_pieces = self.my_pieces
        opp_pieces = self.opp_pieces

        # Move Right
        for x in range(col + 1, 9):
            target_square = x * 10 + row
            if target_square in my_pieces:
                break
            valid.append(piece.square * 100 + target_square)
            if target_square in opp_pieces:
                break

        # Move Left
        for x in range(col - 1, 0, -1):
            target_square = x * 10 + row
            if target_square in my_pieces:
                break
            valid.append(piece.square * 100 + target_square)
            if target_square in opp_pieces:
                break

        # Move Down
        for y in range(row - 1, 0, -1):
            target_square = col * 10 + y
            if target_square in my_pieces:
                break
            valid.append(piece.square * 100 + target_square)
            if target_square in opp_pieces:
                break

        # Move Up
        for y in range(row + 1, 9):
            target_square = col * 10 + y
            if target_square in my_pieces:
                break
            valid.append(piece.square * 100 + target_square)
            if target_square in opp_pieces:
                break

        return valid
                        
    def get_bishop_moves(self, piece):
        valid = []
        col, row = piece.square // 10, piece.square % 10  # Extract integer position
        my_pieces = self.my_pieces
        opp_pieces = self.opp_pieces

        directions = [(-1, -1), (1, -1), (-1, 1), (1, 1)]  # Diagonal directions

        for dx, dy in directions:
            x, y = col, row
            while True:
                x += dx
                y += dy
                
                if x < 1 or x > 8 or y < 1 or y > 8:
                    break
                
                target_square = self.convert(x, y)

                if target_square in my_pieces:  # Blocked by own piece
                    break

                valid.append(piece.square * 100 + target_square)

                if target_square in opp_pieces:  # Capturing opponent piece
                    break  # Stop after capturing

        return valid
    
    def get_knight_moves(self, piece): 
        valid = [] 
        knight_moves = [21, 19, 12, 8, -21, -19, -12, -8] 
        my_pieces = self.my_pieces 

        for move in knight_moves: 
            target_square = piece.square + move 
            col, row = target_square // 10, target_square % 10 

            if 1 <= col <= 8 and 1 <= row <= 8 and target_square not in my_pieces: 
                valid.append(piece.square * 100 + target_square) 

        return valid

    def get_queen_moves(self, piece):
        return self.get_rook_moves(piece) + self.get_bishop_moves(piece)

    def get_king_moves(self, piece):
        valid = []
        col, row = piece.square // 10, piece.square % 10  # Extract board coordinates
        my_piece_squares = set(self.my_pieces)  # Use set for faster lookup

        king_directions = [(-1, -1), (0, -1), (1, -1),
                        (-1, 0),          (1, 0),
                        (-1, 1), (0, 1),  (1, 1)]

        for dx, dy in king_directions:
            x, y = col + dx, row + dy
            if 1 <= x <= 8 and 1 <= y <= 8:
                target_square = x * 10 + y
                if target_square in my_piece_squares:
                    continue  # Skip if our own piece is there
                valid.append(piece.square * 100 + target_square)  # Encode move

        return valid


    def convert(self, col, row):
        return col * 10 + row

    def convert_to_col_row(self, coord):
        if 1 <= coord <= 64:
            col = (coord - 1) % 8 
            row = (coord - 1) // 8
            return (col, row)
        else:
            raise ValueError("Coordinate must be between 1 and 64.")
        
    def mask_invalid_moves(self, logits):
        valid_moves = self.get_legal_moves()
        valid_indices = self.moves_to_indices(valid_moves)

        if len(valid_indices) == 0:
            print("No valid moves found")
            return tf.fill(logits.shape, float("-inf"))

        valid_indices = tf.cast(valid_indices, tf.int32)
        mask = tf.zeros_like(logits)
        mask = tf.tensor_scatter_nd_update(
            mask,
            tf.expand_dims(valid_indices, axis=1),
            tf.ones_like(valid_indices, dtype=tf.float32)
        )

        masked_logits = tf.where(mask == 1, logits, float("-inf"))
        return masked_logits




    def ai_move(self, model):
        """AI makes a valid move using the trained model."""
        self.state = self.get_state()
        self.state = np.expand_dims(self.state, axis=0)  # Add batch dimension
        #print("state", self.state)
        if self.prestate is not None:
            # Check if the state has changed
            if np.array_equal(self.state, self.prestate):
                #print("State has not changed, skipping AI move.")
                return
        self.prestate = self.state
        logits = model.predict(self.state, verbose=0)[0]  # Shape: (4096,)

        masked_logits = self.mask_invalid_moves(logits)
        if tf.reduce_all(tf.math.is_inf(masked_logits)):
            print("All moves invalid — ending turn or game.")
            return

        probabilities = tf.nn.softmax(masked_logits).numpy()
        predicted_move = np.argmax(probabilities)

        from_square_idx = predicted_move // 64
        to_square_idx = predicted_move % 64

        # Convert 0-63 index to 11-88 style
        from_row, from_col = divmod(from_square_idx, 8)
        to_row, to_col = divmod(to_square_idx, 8)

        from_square = (from_row + 1) * 10 + (from_col + 1)
        to_square = (to_row + 1) * 10 + (to_col + 1)

        
        move_str = f"{from_square}{to_square}"
        if int(move_str) not in self.get_legal_moves():
            #print(f"Invalid move generated by AI: {from_square} to {to_square}")
            return
        
        #if self.current_color == self.WHITE:
        #    print(f"AI White move:", move_str)
        #else:
        #    print(f"AI Black move:", move_str)

        self.move_piece(move_str)
