import os

print("Current working directory:")
print(os.getcwd())

print("\nFiles in dataset folder:")

if not os.path.exists("dataset"):
    print("❌ dataset folder NOT FOUND")
else:
    for file in os.listdir("dataset"):
        print(file)
