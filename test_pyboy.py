from pyboy import PyBoy

pyboy = PyBoy("pokemon_red.gb", window="null")
pyboy.set_emulation_speed(0)

for _ in range(500):
    pyboy.tick()

img = pyboy.screen.image
img.save("test_screenshot.png")

print(f"Player X: {pyboy.memory[0xD362]}")
print(f"Player Y: {pyboy.memory[0xD361]}")
print(f"Map ID: {pyboy.memory[0xD35E]}")

pyboy.stop()
print("PyBoy works! Check test_screenshot.png")
