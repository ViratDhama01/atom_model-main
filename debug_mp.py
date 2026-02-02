
import mediapipe
import sys

print(f"MediaPipe file: {mediapipe.__file__}")
try:
    print(f"MediaPipe solutions: {mediapipe.solutions}")
except AttributeError as e:
    print(f"Error accessing mediapipe.solutions: {e}")
    print(f"Dir(mediapipe): {dir(mediapipe)}")

try:
    import mediapipe.python.solutions as solutions
    print("Successfully imported mediapipe.python.solutions")
except ImportError as e:
    print(f"Error importing mediapipe.python.solutions: {e}")
