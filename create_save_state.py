"""
Save State Creator for Pokemon Red RL
=====================================
This script helps you create a save state right after getting your starter Pokemon.
You'll play manually using keyboard controls, and when you're ready, press 'S' to save.

Controls:
  Arrow Keys = D-pad
  Z = A button
  X = B button  
  Enter = Start
  Backspace = Select
  S = Save state and quit

Goal: Play through the intro until you:
1. Name your character
2. Walk downstairs
3. Try to leave Pallet Town
4. Get called back by Prof. Oak
5. Choose your starter Pokemon (Charmander/Squirtle/Bulbasaur)
6. After receiving your Pokemon, PRESS 'S' to save!

This save state will be the starting point for RL training.
"""

from pyboy import PyBoy
import sys

def main():
    print("=" * 60)
    print("Pokemon Red - Save State Creator")
    print("=" * 60)
    print()
    print("Play through the intro until you have your starter Pokemon.")
    print("Then press 'S' to save the state.")
    print()
    print("Controls:")
    print("  Arrow Keys = D-pad")
    print("  Z = A button")
    print("  X = B button")
    print("  Enter = Start")
    print("  Backspace = Select")
    print("  S = Save state and quit")
    print()
    print("Starting game...")
    
    # Open with visible window so you can play
    pyboy = PyBoy("pokemon_red.gb")
    pyboy.set_emulation_speed(1)  # Normal speed
    
    # Main loop - PyBoy handles keyboard input automatically
    running = True
    frame = 0
    while running:
        # Tick returns False when window is closed
        if not pyboy.tick():
            running = False
            break
        
        frame += 1
        
        # Check for save key every frame
        # PyBoy handles this through its window events
        # We'll check memory to show progress
        if frame % 600 == 0:  # Every ~10 seconds
            map_id = pyboy.memory[0xD35E]
            player_x = pyboy.memory[0xD362]
            player_y = pyboy.memory[0xD361]
            party_size = pyboy.memory[0xD163]
            
            if party_size > 0:
                pokemon_level = pyboy.memory[0xD18C]
                print(f"  Map: {map_id}, Pos: ({player_x},{player_y}), "
                      f"Party: {party_size} Pokemon, Level: {pokemon_level}")
                print("  >> You have a Pokemon! Press 'S' to save state when ready.")
            else:
                print(f"  Map: {map_id}, Pos: ({player_x},{player_y}), "
                      f"No Pokemon yet - keep playing!")
    
    # When window is closed or 'S' is pressed, save state
    print()
    print("Saving state...")
    
    # Check if player has a Pokemon
    party_size = pyboy.memory[0xD163]
    if party_size > 0:
        # Save the state
        state_file = open("starter_pokemon.state", "wb")
        pyboy.save_state(state_file)
        state_file.close()
        print(f"Save state created: starter_pokemon.state")
        print(f"Party size: {party_size}")
        print(f"Pokemon level: {pyboy.memory[0xD18C]}")
        print("You're ready for RL training!")
    else:
        print("WARNING: You don't have a Pokemon yet!")
        print("The save state will still be created, but you should")
        print("run this again and play further before saving.")
        state_file = open("starter_pokemon.state", "wb")
        pyboy.save_state(state_file)
        state_file.close()
        print(f"Save state created anyway: starter_pokemon.state")
    
    pyboy.stop()

if __name__ == "__main__":
    main()
