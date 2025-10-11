from tensorflow import keras
from game import Game
import pygame
import numpy as np
import random
import os
import json
from tensorflow.keras.models import save_model
from tensorflow.keras.models import load_model




def load_checkpoint(folder, generation, model_id):
    model_path = os.path.join(folder, f"gen{generation}_model{model_id}.keras")
    metadata_path = os.path.join(folder, f"gen{generation}_model{model_id}.json")

    model = load_model(model_path)
    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    return model, metadata

def save_checkpoint(model, fitness, generation, model_id, folder="checkpoints"):
    os.makedirs(folder, exist_ok=True)
    model_path = os.path.join(folder, f"gen{generation}_model{model_id}.keras")
    metadata_path = os.path.join(folder, f"gen{generation}_model{model_id}.json")

    save_model(model, model_path)

    metadata = {
        "generation": generation,
        "model_id": model_id,
        "fitness": fitness
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f)

def create_model():
    model = keras.Sequential([
        keras.Input(shape=(64,)),  # 8x8 board flattened
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(4096, activation='softmax')  # 64x64 possible moves
    ])
    return model

def play_match(model1, model2, Game):
    game = Game(headless=True)
    game.new_game()

    for i in range(50):
        if game.get_legal_moves() == []:
            if game.current_color == game.WHITE:
                return [0,1]
            else:
                return [1,0]
        if i == 49:
            return [game.get_score(game.WHITE), game.get_score(game.BLACK)]
        
        game.my_pieces = [p.square for p in game.pieces if p.color == game.current_color]
        game.opp_pieces = [p.square for p in game.pieces if p.color != game.current_color]

        current_model = model1 if game.current_color == game.WHITE else model2
        game.ai_move(current_model)

        game.current_color = game.BLACK if game.current_color == game.WHITE else game.WHITE

def mutate_model(parent_model, mutation_rate=0.1):
    child_model = create_model()
    for i, layer in enumerate(parent_model.layers):
        if isinstance(layer, keras.layers.Dense):
            weights = layer.get_weights()
            new_weights = [
                w + mutation_rate * np.random.randn(*w.shape)
                for w in weights
            ]
            child_model.layers[i].set_weights(new_weights)
    return child_model

def evolve_population(population, fitness_scores, retain_top=5):
    sorted_indices = sorted(range(len(fitness_scores)), key=lambda i: fitness_scores[i], reverse=True)
    new_population = [population[i] for i in sorted_indices[:retain_top]]  # Elitism

    while len(new_population) < len(population):
        parent = population[random.choice(sorted_indices[:retain_top])]
        child = mutate_model(parent)
        new_population.append(child)

    return new_population


def train_chess_ai(Game, generations=50, population_size=20, resume_from=None, checkpoint_dir="checkpoints"):
    if resume_from is not None:
        print(f"Resuming from generation {resume_from}")
        best_model, best_metadata = load_checkpoint(checkpoint_dir, resume_from, 0)
        population = [mutate_model(best_model) for _ in range(population_size)]
        start_gen = resume_from + 1
    else:
        population = [create_model() for _ in range(population_size)]
        start_gen = 0

    for generation in range(start_gen, generations):
        print(f"\nGeneration {generation}")
        fitness = [0] * population_size

        # Pairwise tournament
        for i in range(population_size):
            for _ in range(5):
                # Pick a random opponent (not the same model)
                j = random.choice([x for x in range(population_size) if x != i])
                result = play_match(population[i], population[j], Game)
                print(f"Match {i} vs {j}: {result}")
                fitness[i] += result[0]
                fitness[j] += result[1]

        best_index = fitness.index(max(fitness))
        best_model = population[best_index]
        best_fitness = fitness[best_index]

        print(f"Best fitness: {best_fitness}")
        save_checkpoint(best_model, best_fitness, generation, 0, folder=checkpoint_dir)

        # Evolve from best model only
        population = [mutate_model(best_model) for _ in range(population_size)]

    return population


def ai_game():
    """Runs AI vs AI game loop."""
    running = True
    game = Game(False)  # Create a single instance of Game
    pieces = game.new_game()  # Start a new game and place pieces on the board

    # Load the trained model
    #model = keras.models.load_model("chess_ai_model.h5")  # Load the trained model
    model1 = load_checkpoint("checkpoints", 17, 0)[0] #= keras.Sequential([
        #keras.Input(shape=(64,)),
        #keras.layers.Dense(128, activation='relu'),
        #keras.layers.Dense(4096, activation='softmax')  # 64x64 possible moves
    #])

    model2 = load_checkpoint("checkpoints", 17, 0)[0] #= keras.Sequential([
        #keras.Input(shape=(64,)),
        #keras.layers.Dense(128, activation='relu'),
        #keras.layers.Dense(4096, activation='softmax')  # 64x64 possible moves
    #])

    while running:
        pieces = game.pieces  # Get the current pieces on the board
        game.draw_board()  # Draw the chessboard

        # Draw all pieces on the board
        for piece in pieces:
            piece.draw(game.window)

        pygame.display.flip()  # Update the display
        #time.sleep(1)  # Pause briefly to simulate thinking time

        # AI makes a move
        if game.current_color == game.WHITE:
            game.my_pieces = [piece.square for piece in game.pieces if piece.color == game.current_color]
            game.opp_pieces = [piece.square for piece in game.pieces if piece.color != game.current_color]
            if game.get_legal_moves() == []:
                running = False
                print("Game Over!, black wins")
            else:
                game.ai_move(model1)
            game.current_color = game.BLACK
        elif game.current_color == game.BLACK:
            game.my_pieces = [piece.square for piece in game.pieces if piece.color == game.current_color]
            game.opp_pieces = [piece.square for piece in game.pieces if piece.color != game.current_color]
            if game.get_legal_moves() == []:
                running = False
                print("Game Over!, white wins")
            else:
                game.ai_move(model2)
            game.current_color = game.WHITE

    pygame.quit()



def start_game():
    running = True
    game = Game()  # Create a single instance of Game
    pieces = game.new_game()  # Start a new game and place pieces on the board

    #selected_piece = None
    #offset_x, offset_y = 0, 0
    input_text = ""
    
    font = pygame.font.SysFont(None, 36)

    # Main game loop
    while running:
        game.draw_board()  # Draw the chessboard

        # Draw all pieces on the board
        for piece in pieces:
            piece.draw(game.window)

        # Display the text input
        input_surface = font.render(input_text, True, (255, 255, 255))
        game.window.blit(input_surface, (10, game.HEIGHT - 40))  # Display input at the bottom of the screen

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            # Handle key press events
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:  # When Enter is pressed
                    # Parse the input string and move the piece
                    try:
                        move = input_text.strip()
                        # Move the piece
                        game.move_piece(move)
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


    pygame.quit()  # Quit pygame when done

def player_vs_ai(player_color='white'):
    """Allows a human player to play against the AI."""
    running = True
    game = Game()
    pieces = game.new_game()

    input_text = ""
    font = pygame.font.SysFont(None, 36)

    # Setup the AI model
    model = keras.Sequential([
        keras.Input(shape=(64,)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(4096, activation='softmax')  # 64x64 possible moves
    ])

    # Decide colors
    player_is_white = (player_color.lower() == 'white')
    game.current_color = game.WHITE if player_is_white else game.BLACK

    while running:
        pieces = game.pieces
        game.draw_board()

        for piece in pieces:
            piece.draw(game.window)

        # Draw input text
        input_surface = font.render(input_text, True, (255, 255, 255))
        game.window.blit(input_surface, (10, game.HEIGHT - 40))

        pygame.display.flip()

        if game.get_legal_moves() == []:
            print("Game Over! ", end="")
            print("White wins" if game.current_color == game.BLACK else "Black wins")
            break

        # Player's turn
        if (game.current_color == game.WHITE and player_is_white) or \
           (game.current_color == game.BLACK and not player_is_white):

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RETURN:
                        try:
                            move = input_text.strip()
                            game.move_piece(move)
                            game.current_color = game.BLACK if game.current_color == game.WHITE else game.WHITE
                        except Exception as e:
                            print(f"Error: {e}")
                        input_text = ""

                    elif event.key == pygame.K_BACKSPACE:
                        input_text = input_text[:-1]
                    else:
                        input_text += event.unicode

        # AI's turn
        else:
            game.my_pieces = [p.square for p in game.pieces if p.color == game.current_color]
            game.opp_pieces = [p.square for p in game.pieces if p.color != game.current_color]
            game.ai_move(model)
            game.current_color = game.BLACK if game.current_color == game.WHITE else game.WHITE
            #time.sleep(1)  # Optional: Add delay to simulate thinking

    pygame.quit()



if __name__ == "__main__":
    #start_game()
    ai_game()
    #player_vs_ai(player_color='white')
    #trained_population = train_chess_ai(Game, generations=100, population_size=50, resume_from=9, checkpoint_dir="checkpoints")


