"""
Save State Creator for Pokemon Red RL
=====================================
Play the intro by hand until you have your starter Pokemon, then CLOSE
THE GAME WINDOW. The state at that moment is written to
starter_pokemon.state and becomes the starting point for every training
episode.

PyBoy's default keyboard controls:
  Arrow keys = D-pad
  A          = A button
  S          = B button
  Enter      = Start
  Backspace  = Select
  (Avoid Z and X: in PyBoy they are quick-save / quick-load and X can
   throw you back to an older state.)

Goal:
1. Name your character
2. Walk downstairs and try to leave Pallet Town
3. Get called back by Prof. Oak
4. Choose your starter (Charmander / Squirtle / Bulbasaur)
5. Once the Pokemon is in your party, close the window

Usage:
    python create_save_state.py
    python create_save_state.py --rom pokemon_red.gb --out starter_pokemon.state
"""

import argparse
import sys

from pyboy import PyBoy

ADDR_MAP_ID = 0xD35E
ADDR_PLAYER_X = 0xD362
ADDR_PLAYER_Y = 0xD361
ADDR_PARTY_SIZE = 0xD163
ADDR_FIRST_LEVEL = 0xD18C


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--rom", default="pokemon_red.gb")
    p.add_argument("--out", default="starter_pokemon.state")
    p.add_argument("--force", action="store_true",
                   help="save even if you have no Pokemon yet")
    args = p.parse_args()

    print("=" * 60)
    print("Pokemon Red - Save State Creator")
    print("=" * 60)
    print("Controls: arrows = D-pad, A = A, S = B, Enter = Start, Backspace = Select")
    print("Play until you have your starter, then CLOSE THE WINDOW to save.")
    print()

    pyboy = PyBoy(args.rom)
    pyboy.set_emulation_speed(1)

    frame = 0
    told_ready = False
    while pyboy.tick():  # returns False when the window is closed
        frame += 1
        if frame % 600 == 0:  # roughly every 10 seconds
            mem = pyboy.memory
            party = mem[ADDR_PARTY_SIZE]
            where = f"Map {mem[ADDR_MAP_ID]}, pos ({mem[ADDR_PLAYER_X]},{mem[ADDR_PLAYER_Y]})"
            if party > 0:
                if not told_ready:
                    print(f"  {where} | Starter at level {mem[ADDR_FIRST_LEVEL]}. "
                          "Close the window whenever you're ready.")
                    told_ready = True
            else:
                print(f"  {where} | No Pokemon yet, keep playing")

    party = pyboy.memory[ADDR_PARTY_SIZE]
    if party == 0 and not args.force:
        print("\nNo Pokemon in your party, so nothing was saved "
              "(training needs a starter). Run again, or pass --force.")
        pyboy.stop(save=False)
        sys.exit(1)

    with open(args.out, "wb") as f:
        pyboy.save_state(f)
    print(f"\nSaved {args.out} (party size {party}, "
          f"level {pyboy.memory[ADDR_FIRST_LEVEL]}). Ready for training!")
    pyboy.stop(save=False)


if __name__ == "__main__":
    main()
